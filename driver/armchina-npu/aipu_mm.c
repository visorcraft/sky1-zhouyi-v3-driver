// SPDX-License-Identifier: GPL-2.0
/* Copyright (c) 2023-2025 Arm Technology (China) Co. Ltd. */

#include <linux/types.h>
#include <linux/moduleparam.h>
#include <linux/overflow.h>
#include <asm/cacheflush.h>
#include <linux/mm.h>
#include <linux/version.h>
#include <linux/of.h>
#include <linux/dma-mapping.h>
#include <linux/slab.h>
#include <linux/vmalloc.h>
#include <linux/iommu.h>
#include <linux/bitmap.h>
#include <linux/iova.h>
#include <linux/dma-mapping.h>
#include <linux/acpi.h>
#include "config.h"
#include "aipu_priv.h"
#include "aipu_mm.h"
#include "aipu_common.h"
#include "aipu_dma_buf.h"

/* Forward declarations for V3 custom IOVA support */
static int aipu_mm_v3_reserve_never_map_zones(struct aipu_memory_manager *mm);
static int aipu_mm_v3_block_invalidate(struct aipu_memory_manager *mm,
				       struct aipu_phy_block *block, u64 offset, u64 size);
static void aipu_mm_v3_buffer_release(struct kref *kref);
static struct aipu_iova_buffer *aipu_mm_v3_get_buffer_by_iova(struct aipu_memory_manager *mm,
							      u64 iova, struct file *filp);
static struct aipu_iova_buffer *aipu_mm_v3_get_owned_buffer_by_pa(struct aipu_memory_manager *mm,
								  u64 dev_pa, struct file *filp,
								  u64 *out_iova, u32 *out_asid);
static bool aipu_mm_v3_unlink_buffer_locked(struct aipu_memory_manager *mm,
					    struct aipu_iova_buffer *buffer);
static void aipu_mm_v3_unlink_and_put_buffer(struct aipu_memory_manager *mm,
					     struct aipu_iova_buffer *buffer);
static bool aipu_mm_v3_range_is_mapped(struct iommu_domain *domain, u64 start, u64 size,
				       u64 *conflict_iova, phys_addr_t *conflict_pa);
static bool aipu_mm_v3_retry_unmap_range(struct iommu_domain *domain, u64 start, u64 size);
static bool aipu_mm_v3_clear_failed_map(struct iommu_domain *domain, u64 start, u64 size);
static void aipu_wslot_cleanup_all(struct aipu_memory_manager *mm, bool domain_detached);
static void aipu_mm_v3_cleanup_quarantine(struct aipu_memory_manager *mm, bool domain_detached);
static struct aipu_iova_buffer *aipu_mm_v3_alloc_iova_internal(struct aipu_memory_manager *mm,
							       struct aipu_buf_request *buf_req,
							       struct file *filp, bool publish);
static void aipu_mm_v3_publish_buffer(struct aipu_memory_manager *mm,
				      struct aipu_iova_buffer *buffer);
static void aipu_mm_v3_rollback_unpublished_phy_block(struct aipu_memory_manager *mm,
						      struct aipu_iova_buffer *buffer,
						      struct aipu_phy_block *block);

/*
 * Invalidate a range WITHOUT cleaning and without the trailing
 * barrier -- flush_range_nb's contract, for the other half of the operation.
 *
 * A file-static and not a struct __cache_ops member on purpose: that struct is
 * embedded in struct aipu_memory_manager, so one more pointer in it moves every
 * field after it and displaces some forty functions that this change does not
 * touch. The ops table is identical for every mm anyway -- init_cache_ops fills
 * it from the arch, once -- so a static costs nothing but the symbol.
 */
static void (*aipu_invalidate_range_nb)(void *vaddr, size_t size);

#define EXIT_ENCODE_BUF_SIZE (1024)
struct exporter_dma_buf {
	void *vaddr;
	dma_addr_t paddr;
	size_t size;
	struct dma_buf *dmabuf;
	struct list_head list;
	struct page **pages;
	int fd;
};
static struct aipu_mem_region *aipu_mm_get_region_locked(struct aipu_memory_manager *mm,
						       u64 iova, struct file *filp,
						       bool check_owner);
static struct aipu_mem_region *aipu_mm_get_region(struct aipu_memory_manager *mm,
						u64 iova, struct file *filp,
						bool check_owner);
static struct aipu_tcb_buf *aipu_mm_find_tbuf_in_region_no_lock(struct aipu_memory_manager *mm,
								struct aipu_mem_region *reg,
								u64 iova);
static struct aipu_tcb_buf *aipu_mm_v3_get_tcb_buf_locked(struct aipu_memory_manager *mm,
							  u64 pa);
static int init_cache_ops(struct aipu_memory_manager *mm);

/*
 * The address indexes (kmd-walk). Every job submit resolves a handful of
 * caller-supplied addresses to their buffers: three ownership checks
 * (aipu_mm_v3_pa_owned_by), two kernel aliases of TCBs (aipu_mm_get_tcb) and
 * two TCB descriptors (aipu_mm_v3_find_tcb_buf_no_lock). Each used to walk a
 * list of every buffer on the device, ~30 ns a buffer under buffer_mutex: a
 * submit cost 22 us with a few buffers and 608 us with 20 000. The lists stay
 * (fd-close sweeps, exec_id lookups and the debug dump walk them, none per
 * submit); these trees answer the address lookups.
 *
 * mm->buffer_tree holds every buffer on buffer_list, keyed by iova_start,
 * under buffer_mutex. Buffer IOVA ranges come from the one iova_domain and are
 * removed from the tree before their IOVA is returned to it, so the ranges in
 * the tree are disjoint and the floor lookup below returns the one buffer the
 * list walk would have returned, or none.
 */
static void aipu_buffer_tree_insert(struct aipu_memory_manager *mm,
				    struct aipu_iova_buffer *buffer)
{
	struct rb_node **link = &mm->buffer_tree.rb_node, *parent = NULL;
	struct rb_node *nb;
	struct aipu_iova_buffer *b;

	while (*link) {
		parent = *link;
		b = rb_entry(parent, struct aipu_iova_buffer, rb);
		if (buffer->iova_start < b->iova_start)
			link = &parent->rb_left;
		else
			link = &parent->rb_right;
	}
	rb_link_node(&buffer->rb, parent, link);
	rb_insert_color(&buffer->rb, &mm->buffer_tree);

	/* the disjointness the lookups rely on; iova_domain guarantees it */
	nb = rb_prev(&buffer->rb);
	if (nb) {
		b = rb_entry(nb, struct aipu_iova_buffer, rb);
		WARN_ONCE(b->iova_start + b->iova_size > buffer->iova_start,
			  "aipu_mm: buffer IOVA 0x%llx+0x%llx overlaps 0x%llx+0x%llx\n",
			  buffer->iova_start, buffer->iova_size, b->iova_start, b->iova_size);
	}
	nb = rb_next(&buffer->rb);
	if (nb) {
		b = rb_entry(nb, struct aipu_iova_buffer, rb);
		WARN_ONCE(buffer->iova_start + buffer->iova_size > b->iova_start,
			  "aipu_mm: buffer IOVA 0x%llx+0x%llx overlaps 0x%llx+0x%llx\n",
			  buffer->iova_start, buffer->iova_size, b->iova_start, b->iova_size);
	}
}

static void aipu_buffer_tree_erase(struct aipu_memory_manager *mm,
				   struct aipu_iova_buffer *buffer)
{
	if (RB_EMPTY_NODE(&buffer->rb))
		return;
	rb_erase(&buffer->rb, &mm->buffer_tree);
	RB_CLEAR_NODE(&buffer->rb);
}

/* the buffer whose IOVA range contains @iova, or NULL; under buffer_mutex */
static struct aipu_iova_buffer *aipu_buffer_tree_find(struct aipu_memory_manager *mm, u64 iova)
{
	struct rb_node *n = mm->buffer_tree.rb_node;
	struct aipu_iova_buffer *b, *floor = NULL;

	while (n) {
		b = rb_entry(n, struct aipu_iova_buffer, rb);
		if (iova < b->iova_start) {
			n = n->rb_left;
		} else {
			floor = b;
			n = n->rb_right;
		}
	}
	if (floor && iova - floor->iova_start < floor->iova_size)
		return floor;
	return NULL;
}

/*
 * mm->v3_tcb_tree: the V3 TCB descriptors on v3_tcb_buf_head, keyed by head,
 * under mm->slock. A descriptor leaves the tree (and the list) when the
 * buffer holding it is destroyed -- by FREE_BUF as before, and now also at
 * fd close, which used to leave it on the list for the module's lifetime.
 */
static struct aipu_tcb_buf *aipu_tcb_tree_find_covering_locked(struct aipu_memory_manager *mm,
							       u64 pa)
{
	struct rb_node *n = mm->v3_tcb_tree.rb_node;
	struct aipu_tcb_buf *curr, *floor = NULL;

	while (n) {
		curr = rb_entry(n, struct aipu_tcb_buf, rb);
		if (pa < curr->head) {
			n = n->rb_left;
		} else {
			floor = curr;
			n = n->rb_right;
		}
	}
	if (floor && !floor->removed && (pa == floor->head || pa <= floor->tail))
		return floor;
	return NULL;
}

static void aipu_tcb_tree_insert(struct aipu_memory_manager *mm, struct aipu_tcb_buf *tbuf)
{
	struct rb_node **link = &mm->v3_tcb_tree.rb_node, *parent = NULL;
	struct aipu_tcb_buf *t;

	while (*link) {
		parent = *link;
		t = rb_entry(parent, struct aipu_tcb_buf, rb);
		if (tbuf->head == t->head) {
			/* cannot happen while buffers are disjoint; keep the new one findable */
			WARN_ONCE(1, "aipu_mm: two TCB descriptors at 0x%llx\n", tbuf->head);
			rb_replace_node(parent, &tbuf->rb, &mm->v3_tcb_tree);
			RB_CLEAR_NODE(&t->rb);
			return;
		}
		if (tbuf->head < t->head)
			link = &parent->rb_left;
		else
			link = &parent->rb_right;
	}
	rb_link_node(&tbuf->rb, parent, link);
	rb_insert_color(&tbuf->rb, &mm->v3_tcb_tree);
}

static void aipu_tcb_buf_release(struct kref *kref)
{
	struct aipu_tcb_buf *tbuf = container_of(kref, struct aipu_tcb_buf, kref);

	if (tbuf->mm && tbuf->mm->tbuf_cache)
		kmem_cache_free(tbuf->mm->tbuf_cache, tbuf);
}

static inline void aipu_tcb_buf_get(struct aipu_tcb_buf *tbuf)
{
	if (tbuf)
		kref_get(&tbuf->kref);
}

static inline void aipu_tcb_buf_put(struct aipu_tcb_buf *tbuf)
{
	if (tbuf)
		kref_put(&tbuf->kref, aipu_tcb_buf_release);
}

/* unlink a V3 TCB descriptor from the tree and the list and drop its table ref; under slock */
static void aipu_tcb_buf_remove_no_lock(struct aipu_memory_manager *mm, struct aipu_tcb_buf *tbuf)
{
	if (!tbuf || tbuf->removed)
		return;
	tbuf->removed = true;
	if (!RB_EMPTY_NODE(&tbuf->rb)) {
		rb_erase(&tbuf->rb, &mm->v3_tcb_tree);
		RB_CLEAR_NODE(&tbuf->rb);
	}
	list_del_init(&tbuf->node);
	aipu_tcb_buf_put(tbuf);
}

/* drop every V3 TCB descriptor whose head lies in [lo, hi) */
static void aipu_tcb_bufs_drop_range(struct aipu_memory_manager *mm, u64 lo, u64 hi)
{
	struct rb_node *n, *next;
	struct aipu_tcb_buf *t, *first = NULL;
	unsigned long flags;

	if (!mm->v3_tcb_buf_head || lo >= hi)
		return;

	spin_lock_irqsave(&mm->slock, flags);
	n = mm->v3_tcb_tree.rb_node;
	while (n) {
		t = rb_entry(n, struct aipu_tcb_buf, rb);
		if (t->head >= lo) {
			first = t;
			n = n->rb_left;
		} else {
			n = n->rb_right;
		}
	}
	for (n = first ? &first->rb : NULL; n; n = next) {
		t = rb_entry(n, struct aipu_tcb_buf, rb);
		if (t->head >= hi)
			break;
		next = rb_next(n);
		aipu_tcb_buf_remove_no_lock(mm, t);
	}
	spin_unlock_irqrestore(&mm->slock, flags);
}

static void aipu_copy_tcb_aligned(struct aipu_tcb *dst, const struct aipu_tcb *src)
{
	u64 *d = (u64 *)dst;
	const u64 *s = (const u64 *)src;
	size_t i;

	BUILD_BUG_ON(sizeof(struct aipu_tcb) % sizeof(u64) != 0);
	for (i = 0; i < sizeof(struct aipu_tcb) / sizeof(u64); i++)
		d[i] = s[i];
}

int aipu_mm_hold_tcb_buf_alloc(struct aipu_memory_manager *mm, struct aipu_job *kern_job)
{
	struct aipu_hold_tcb_buf *htbuf = NULL;
	struct aipu_hold_tcb_buf *htbuf_head = mm->hold_tcb_head;
	struct aipu_tcb_buf *prev_tbuf = NULL;
	struct aipu_tcb_buf *curr_tbuf = NULL;
	struct aipu_iova_buffer *hold_iova_buf = NULL;
	struct aipu_iova_buffer *prev_iova_buf = NULL;
	struct aipu_mem_region *hold_reg = NULL;
	struct aipu_mem_region *prev_reg = NULL;
	struct aipu_buf_request buf;
	unsigned long flags;
	int ret = 0;
	struct aipu_job_desc *desc = &kern_job->desc;
	struct aipu_tcb *tcb = NULL;
	struct aipu_tcb *prev = NULL;
	void *tcb_kva = NULL;
	void *prev_kva = NULL;
	char *va = NULL;
	u64 encode_offset = sizeof(struct aipu_tcb) * 2;
	int malloc_flag = 0;
	bool find_htbuf = false;
	unsigned char exit_encode[] = {
		0x00, 0x80, 0x4f, 0x01,
		0xff, 0x7f, 0x0c, 0x40,
		0xff, 0x7f, 0x0c, 0x40,
		0xff, 0x7f, 0x0c, 0x40
	};

	if (!mm || !kern_job || !htbuf_head)
		return -EINVAL;

	/*
	 * Validate and pin the caller's last_task_tcb_pa (alignment, ownership,
	 * TCB buffer type in ASID 0, and complete sizeof(struct aipu_tcb) extent)
	 * BEFORE claiming/allocating a hold TCB or dereferencing any pointer.
	 */
	ret = aipu_mm_v3_validate_and_pin_range(mm, desc->last_task_tcb_pa,
						sizeof(struct aipu_tcb), 16,
						kern_job->filp, true, true,
						&prev_iova_buf, &prev_reg, &prev_kva, NULL);
	if (ret) {
		dev_err(mm->dev, "invalid last_task_tcb_pa 0x%llx (%d)\n",
			desc->last_task_tcb_pa, ret);
		return ret;
	}
	prev = (struct aipu_tcb *)prev_kva;

	/*
	 * Find an idle hold TCB buffer that is NOT referenced as any partition/QoS
	 * chain tail (tail_refs == 0) and NOT currently bound to another job.
	 */
	spin_lock_irqsave(&mm->shlock, flags);
	list_for_each_entry(htbuf, &htbuf_head->node, node) {
		if (htbuf->status == AIPU_MEM_HOLD_TYPE_IDLE &&
		    htbuf->tail_refs == 0 && !htbuf->job_bound) {
			htbuf->status = AIPU_MEM_HOLD_TYPE_LINKING;
			htbuf->job_bound = true;
			find_htbuf = true;
			dev_dbg(mm->dev, "found hold index %llu tcb 0x%llx from list.\n",
				htbuf->index, htbuf->head);
			break;
		}
	}
	spin_unlock_irqrestore(&mm->shlock, flags);

	/* malloc new hold tcb buffer */
	if (!find_htbuf) {
		struct aipu_iova_buffer *enc_buf = NULL;
		struct aipu_mem_region *enc_reg = NULL;
		void *enc_kva = NULL;

		htbuf = kmem_cache_zalloc(mm->hold_tbuf_cache, GFP_KERNEL);
		if (!htbuf) {
			ret = -ENOMEM;
			dev_err(mm->dev, "alloc cache hold tcb buffer failed");
			goto CACHE_FAIL;
		}

		INIT_LIST_HEAD(&htbuf->node);
		memset(&buf, 0, sizeof(buf));
		buf.bytes = sizeof(struct aipu_tcb) + EXIT_ENCODE_BUF_SIZE;
		buf.align_in_page = 1;
		buf.region = AIPU_BUF_REGION_DEFAULT;
		buf.data_type = AIPU_MM_DATA_TYPE_TCB;
		buf.asid = AIPU_BUF_ASID_0;
		buf.alloc_mode = AIPU_DMA_BUF_MALLOC_DEFAULT;
		ret = aipu_mm_alloc(mm, &buf, NULL);
		if (ret) {
			dev_err(mm->dev, "alloc hold tcb buffer failed");
			ret = -ENOMEM;
			goto MALLOC_TCB_FAIL;
		}

		malloc_flag = 1;
		spin_lock_irqsave(&mm->shlock, flags);
		htbuf->desc = buf.desc;
		htbuf->head = buf.desc.pa;
		htbuf->next_head = 0;
		htbuf->prev_tail = 0;
		htbuf->prev_head = 0;
		htbuf->prev_hold_tcb = 0;
		htbuf->prev_htbuf = NULL;
		htbuf->prev_tail_tcb = NULL;
		htbuf->prev_tbuf = NULL;
		htbuf->status = AIPU_MEM_HOLD_TYPE_LINKING;
		htbuf->tail_refs = 0;
		htbuf->job_bound = true;
		htbuf->index = htbuf_head->next_index++;
		htbuf_head->nums++;
		list_add(&htbuf->node, &htbuf_head->node);
		spin_unlock_irqrestore(&mm->shlock, flags);

		ret = aipu_mm_v3_validate_and_pin_range(mm, htbuf->head + encode_offset,
							sizeof(exit_encode), 16,
							NULL, true, true,
							&enc_buf, &enc_reg, &enc_kva, NULL);
		if (ret) {
			dev_err(mm->dev, "get encode va failed (%d).", ret);
			ret = -EFAULT;
			goto VA_FAIL;
		}
		va = (char *)enc_kva;
		memcpy(va, exit_encode, sizeof(exit_encode));
		dma_wmb();
		if (enc_buf)
			aipu_mm_v3_buffer_put(enc_buf);
		if (enc_reg)
			aipu_mm_region_put(enc_reg);
		dev_dbg(mm->dev, "malloc hold index %llu\n", htbuf->index);
	}

	ret = aipu_mm_v3_validate_and_pin_range(mm, htbuf->head, sizeof(struct aipu_tcb), 16,
						NULL, true, true,
						&hold_iova_buf, &hold_reg, &tcb_kva, NULL);
	if (ret) {
		dev_err(mm->dev, "get hold tcb buffer failed (%d)", ret);
		ret = -EFAULT;
		goto VA_FAIL;
	}
	tcb = (struct aipu_tcb *)tcb_kva;

	/* Acquire referenced TCB descriptors BEFORE copying or mutating TCB state. */
	if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 && mm->use_v3_custom_iova) {
		spin_lock_irqsave(&mm->slock, flags);
		curr_tbuf = aipu_mm_v3_get_tcb_buf_locked(mm, htbuf->head);
		if (!curr_tbuf) {
			dev_err(mm->dev, "V3: no TCB buffer found for hold iova 0x%llx",
				htbuf->head);
			ret = -EFAULT;
			spin_unlock_irqrestore(&mm->slock, flags);
			goto VA_FAIL;
		}
		prev_tbuf = aipu_mm_v3_get_tcb_buf_locked(mm, desc->last_task_tcb_pa);
		if (!prev_tbuf) {
			dev_err(mm->dev, "V3: no TCB buffer found for task iova 0x%llx",
				desc->last_task_tcb_pa);
			ret = -EFAULT;
			spin_unlock_irqrestore(&mm->slock, flags);
			goto VA_FAIL;
		}
		spin_unlock_irqrestore(&mm->slock, flags);
	} else {
		if (!hold_reg || !prev_reg) {
			ret = -EFAULT;
			goto VA_FAIL;
		}

		spin_lock_irqsave(&mm->slock, flags);
		curr_tbuf = aipu_mm_find_tbuf_in_region_no_lock(mm, hold_reg, htbuf->head);
		if (!curr_tbuf || !kref_get_unless_zero(&curr_tbuf->kref)) {
			curr_tbuf = NULL;
			dev_err(mm->dev, "no TCB buffer is found at iova 0x%llx", htbuf->head);
			ret = -EFAULT;
			spin_unlock_irqrestore(&mm->slock, flags);
			goto VA_FAIL;
		}
		prev_tbuf = aipu_mm_find_tbuf_in_region_no_lock(mm, prev_reg, desc->last_task_tcb_pa);
		if (!prev_tbuf || !kref_get_unless_zero(&prev_tbuf->kref)) {
			prev_tbuf = NULL;
			dev_err(mm->dev, "no TCB buffer is found at iova 0x%llx",
				desc->last_task_tcb_pa);
			ret = -EFAULT;
			spin_unlock_irqrestore(&mm->slock, flags);
			goto VA_FAIL;
		}
		spin_unlock_irqrestore(&mm->slock, flags);
	}

	/* Populate hold TCB and publish per-job hold metadata under mm->shlock. */
	spin_lock_irqsave(&mm->shlock, flags);
	aipu_copy_tcb_aligned(tcb, prev);
	tcb->flag = TCB_FLAG_TASK_TYPE_TASK |
		    TCB_FLAG_END_TYPE_GROUP_END |
		    TCB_FLAG_END_TYPE_GRID_END;
	tcb->next = 0;
	tcb->task.interrupt_en &= ~INTERRUPT_TEC;
	tcb->task.spc = lower_32_bits(htbuf->head + encode_offset -
				      aipu_mm_get_asid_base(mm, AIPU_BUF_ASID_0));
	tcb->task.tcbp = lower_32_bits(htbuf->head - aipu_mm_get_asid_base(mm, AIPU_BUF_ASID_0));
	dma_wmb();

	curr_tbuf->tail_tcb = tcb;
	curr_tbuf->dep_job_id = 0;
	curr_tbuf->pinned = false;

	prev->next = lower_32_bits(htbuf->head - aipu_mm_get_asid_base(mm, AIPU_BUF_ASID_0));
	dma_wmb();
	htbuf->status = AIPU_MEM_HOLD_TYPE_LINK_PREV;
	htbuf->hold_tcb = tcb;
	htbuf->prev_tail_tcb = prev;
	htbuf->prev_tail = desc->last_task_tcb_pa;
	htbuf->prev_head = desc->head_tcb_pa;
	htbuf->prev_hold_tcb = 0;
	htbuf->prev_htbuf = NULL;
	/* Ownership of prev_tbuf ref transfers to htbuf (dropped in aipu_mm_unlink_tcb_htbuf). */
	htbuf->prev_tbuf = prev_tbuf;
	prev_tbuf = NULL;
	kern_job->curr_hold_tcb = htbuf->head;
	kern_job->hold_htbuf = htbuf;
	spin_unlock_irqrestore(&mm->shlock, flags);

	aipu_tcb_buf_put(curr_tbuf);
	if (hold_iova_buf)
		aipu_mm_v3_buffer_put(hold_iova_buf);
	if (hold_reg)
		aipu_mm_region_put(hold_reg);
	if (prev_iova_buf)
		aipu_mm_v3_buffer_put(prev_iova_buf);
	if (prev_reg)
		aipu_mm_region_put(prev_reg);
	return 0;

VA_FAIL:
	if (curr_tbuf)
		aipu_tcb_buf_put(curr_tbuf);
	if (prev_tbuf)
		aipu_tcb_buf_put(prev_tbuf);
	if (hold_iova_buf)
		aipu_mm_v3_buffer_put(hold_iova_buf);
	if (hold_reg)
		aipu_mm_region_put(hold_reg);
	spin_lock_irqsave(&mm->shlock, flags);
	if (malloc_flag == 1) {
		list_del_init(&htbuf->node);
		htbuf_head->nums--;
	} else {
		/* un-claim the reused buffer so the idle search finds it again */
		htbuf->status = AIPU_MEM_HOLD_TYPE_IDLE;
		htbuf->job_bound = false;
	}
	spin_unlock_irqrestore(&mm->shlock, flags);
	if (malloc_flag == 1) {
		aipu_mm_free(mm, &buf.desc, NULL, true);
		kmem_cache_free(mm->hold_tbuf_cache, htbuf);
	}
	if (prev_iova_buf)
		aipu_mm_v3_buffer_put(prev_iova_buf);
	if (prev_reg)
		aipu_mm_region_put(prev_reg);
	return ret;
MALLOC_TCB_FAIL:
	kmem_cache_free(mm->hold_tbuf_cache, htbuf);
CACHE_FAIL:
	if (prev_iova_buf)
		aipu_mm_v3_buffer_put(prev_iova_buf);
	if (prev_reg)
		aipu_mm_region_put(prev_reg);
	return ret;
}

static void aipu_mm_hold_tcb_buf_free(struct aipu_memory_manager *mm)
{
	struct aipu_hold_tcb_buf *htbuf_head = mm->hold_tcb_head;
	struct aipu_hold_tcb_buf *htbuf = NULL;
	struct aipu_hold_tcb_buf *next = NULL;
	struct aipu_buf_desc buf;

	if (!htbuf_head)
		return;

	list_for_each_entry_safe(htbuf, next, &htbuf_head->node, node) {
		dev_dbg(mm->dev, "t %d i %llu s %d tr %u ch 0x%llx pht 0x%llx"
			" pt 0x%llx ph 0x%llx nh 0x%llx\n", htbuf_head->nums,
			htbuf->index, htbuf->status, htbuf->tail_refs,
			htbuf->head, htbuf->prev_hold_tcb, htbuf->prev_tail,
			htbuf->prev_head, htbuf->next_head);
		if (htbuf->prev_tbuf) {
			aipu_tcb_buf_put(htbuf->prev_tbuf);
			htbuf->prev_tbuf = NULL;
		}
		htbuf->prev_tail_tcb = NULL;
		htbuf->tail_refs = 0;
		htbuf->job_bound = false;
		memset(&buf, 0, sizeof(buf));
		buf.pa = htbuf->head;
		buf.region = AIPU_BUF_REGION_DEFAULT;
		buf.asid = AIPU_BUF_ASID_0;
		aipu_mm_free(mm, &buf, NULL, true);
		list_del(&htbuf->node);
		kmem_cache_free(mm->hold_tbuf_cache, htbuf);
		htbuf_head->nums--;
	}
	htbuf_head->hold_tcb = NULL;
}

struct aipu_hold_tcb_buf *aipu_mm_get_hold_htbuf(struct aipu_memory_manager *mm, u64 hold_tcb_pa)
{
	struct aipu_hold_tcb_buf *htbuf_head;
	struct aipu_hold_tcb_buf *htbuf = NULL;
	struct aipu_hold_tcb_buf *ret = NULL;
	unsigned long flags = 0;

	if (!mm || !mm->hold_tcb_head)
		return NULL;

	htbuf_head = mm->hold_tcb_head;
	spin_lock_irqsave(&mm->shlock, flags);
	list_for_each_entry(htbuf, &htbuf_head->node, node) {
		if (htbuf->head == hold_tcb_pa) {
			ret = htbuf;
			break;
		}
	}
	spin_unlock_irqrestore(&mm->shlock, flags);

	return ret;
}

void aipu_mm_hold_tcb_pin_tail(struct aipu_memory_manager *mm, struct aipu_hold_tcb_buf *htbuf)
{
	unsigned long flags = 0;

	if (!mm || !htbuf)
		return;

	spin_lock_irqsave(&mm->shlock, flags);
	htbuf->tail_refs++;
	spin_unlock_irqrestore(&mm->shlock, flags);
}

void aipu_mm_hold_tcb_unpin_tail(struct aipu_memory_manager *mm, struct aipu_hold_tcb_buf *htbuf)
{
	unsigned long flags = 0;

	if (!mm || !htbuf)
		return;

	spin_lock_irqsave(&mm->shlock, flags);
	if (!WARN_ON_ONCE(!htbuf->tail_refs))
		htbuf->tail_refs--;
	spin_unlock_irqrestore(&mm->shlock, flags);
}

bool aipu_mm_htbuf_has_pprint(struct aipu_memory_manager *mm, struct aipu_hold_tcb_buf *htbuf)
{
	unsigned long flags = 0;
	bool has_pprint = false;

	if (!mm || !htbuf)
		return false;

	spin_lock_irqsave(&mm->shlock, flags);
	if (htbuf->prev_tail_tcb)
		has_pprint = htbuf->prev_tail_tcb->task.pprint != 0;
	spin_unlock_irqrestore(&mm->shlock, flags);
	return has_pprint;
}

static struct aipu_tcb_buf *create_tcb_buf(struct aipu_memory_manager *mm,
					   struct aipu_mem_region *reg)
{
	struct aipu_tcb_buf *tbuf = NULL;

	tbuf = kmem_cache_zalloc(mm->tbuf_cache, GFP_KERNEL);
	if (tbuf) {
		kref_init(&tbuf->kref);
		tbuf->mm = mm;
		tbuf->removed = false;
		INIT_LIST_HEAD(&tbuf->node);
		RB_CLEAR_NODE(&tbuf->rb);
		tbuf->reg = reg;
	}
	return tbuf;
}

static void destroy_tcb_buf(struct aipu_memory_manager *mm, struct aipu_tcb_buf *tbuf)
{
	unsigned long flags = 0;

	if (tbuf) {
		spin_lock_irqsave(&mm->slock, flags);
		tbuf->removed = true;
		list_del_init(&tbuf->node);
		spin_unlock_irqrestore(&mm->slock, flags);
		aipu_tcb_buf_put(tbuf);
	}
}

static void aipu_mm_destroy_region(struct aipu_memory_manager *mm, struct aipu_mem_region *reg);

static void aipu_mm_region_release(struct kref *kref)
{
	struct aipu_mem_region *reg = container_of(kref, struct aipu_mem_region, kref);
	struct aipu_memory_manager *mm = reg->mm;
	struct aipu_priv *aipu;
	unsigned long flags;

	if (!mm || !reg->base_va) {
		aipu_mm_destroy_region(mm, reg);
		return;
	}

	aipu = container_of(mm, struct aipu_priv, mm);
	if (READ_ONCE(mm->hw_quiesced_for_teardown) ||
	    READ_ONCE(mm->hw_dma_unquiesced) ||
	    (READ_ONCE(mm->dma_res_writer) == current && !armchina_aipu_has_active_jobs(aipu))) {
		aipu_mm_destroy_region(mm, reg);
		return;
	}

	if (aipu_dma_res_write_trylock(mm)) {
		if (!armchina_aipu_has_active_jobs(aipu)) {
			aipu_mm_destroy_region(mm, reg);
			aipu_dma_res_write_unlock(mm);
			return;
		}
		aipu_dma_res_write_unlock(mm);
	}

	spin_lock_irqsave(&mm->deferred_reclaim_lock, flags);
	list_add_tail(&reg->deferred_node, &mm->deferred_regions);
	atomic_inc(&mm->deferred_reclaim_pending);
	spin_unlock_irqrestore(&mm->deferred_reclaim_lock, flags);

	smp_mb();
	if (!armchina_aipu_has_active_jobs(aipu))
		armchina_aipu_schedule_deferred_reclaim(aipu);
}

void aipu_mm_region_put(struct aipu_mem_region *reg)
{
	if (reg)
		kref_put(&reg->kref, aipu_mm_region_release);
}

static struct aipu_mem_region *aipu_mm_get_region_locked(struct aipu_memory_manager *mm,
							 u64 iova, struct file *filp,
							 bool check_owner)
{
	struct aipu_mem_region *reg = NULL;
	struct aipu_mem_region_obj *obj = NULL;

	if (!mm || !mm->mem.head)
		return NULL;

	list_for_each_entry(obj, &mm->mem.head->list, list) {
		reg = obj->reg;
		if (!reg || reg->unlinked)
			continue;
		if (check_owner && reg->filp != filp)
			continue;
		if (iova >= reg->base_iova && (iova - reg->base_iova < reg->bytes) &&
		    kref_get_unless_zero(&reg->kref))
			return reg;
	}

	return NULL;
}

static struct aipu_mem_region *aipu_mm_get_region(struct aipu_memory_manager *mm,
						  u64 iova, struct file *filp,
						  bool check_owner)
{
	struct aipu_mem_region *reg;

	if (!mm)
		return NULL;

	mutex_lock(&mm->lock);
	reg = aipu_mm_get_region_locked(mm, iova, filp, check_owner);
	mutex_unlock(&mm->lock);
	return reg;
}

int aipu_mm_pin_region_backing(struct aipu_memory_manager *mm, u64 dev_pa,
			       struct aipu_mem_region **out_reg, void **out_va)
{
	struct aipu_mem_region *reg;

	if (!mm || !out_reg || !out_va)
		return -EINVAL;

	*out_reg = NULL;
	*out_va = NULL;

	reg = aipu_mm_get_region(mm, dev_pa, NULL, true);
	if (!reg || !reg->base_va) {
		aipu_mm_region_put(reg);
		return -EFAULT;
	}

	*out_reg = reg;
	*out_va = (char *)reg->base_va + (dev_pa - reg->base_iova);
	return 0;
}

static struct aipu_tcb_buf *aipu_mm_find_tbuf_in_region_no_lock(struct aipu_memory_manager *mm,
								struct aipu_mem_region *reg,
								u64 iova)
{
	struct aipu_tcb_buf *curr = NULL;

	list_for_each_entry(curr, &reg->tcb_buf_head->node, node) {
		if (iova >= curr->head && iova <= curr->tail)
			return curr;
	}

	return NULL;
}

static void aipu_mm_destroy_region(struct aipu_memory_manager *mm, struct aipu_mem_region *reg)
{
	struct aipu_tcb_buf *tbuf = NULL;
	struct aipu_tcb_buf *next = NULL;

	if (!mm || !reg)
		return;

	/* release allocation to system unless unquiesced DMA prohibits freeing */
	if (reg->base_va) {
		if (unlikely(READ_ONCE(mm->hw_dma_unquiesced))) {
			dev_err_once(reg->dev,
				     "skipping dma_free_attrs for unquiesced DMA region\n");
		} else {
			dma_free_attrs(reg->dev, reg->bytes, reg->base_va, reg->base_pa,
				       reg->attrs);
		}
		reg->base_va = NULL;
		reg->base_iova = 0;
	}

	if (reg->tcb_buf_head) {
		list_for_each_entry_safe(tbuf, next, &reg->tcb_buf_head->node, node)
			destroy_tcb_buf(mm, tbuf);

		destroy_tcb_buf(mm, reg->tcb_buf_head);
		reg->tcb_buf_head = NULL;
	}

	reg->bytes = 0;
	kmem_cache_free(mm->reg_cache, reg);
}

static struct aipu_mem_region *aipu_mm_create_region(struct aipu_memory_manager *mm,
						     struct aipu_mem_region_obj *obj,
						     enum aipu_mem_region_type type,
						     u64 size)
{
	int ret = 0;
	void *va = NULL;
	struct aipu_mem_region *reg = NULL;

	if (!mm || !obj)
		return NULL;

	reg = kmem_cache_zalloc(mm->reg_cache, GFP_KERNEL);
	if (!reg)
		return NULL;

	kref_init(&reg->kref);
	reg->mm = mm;
	reg->unlinked = false;
	INIT_LIST_HEAD(&reg->deferred_node);
	reg->type = type;
	reg->bytes = size;
	reg->obj = obj;
	reg->dev = mm->dev;

	/* only head of the list is created; for v3; */
	reg->tcb_buf_head = create_tcb_buf(mm, reg);
	if (!reg->tcb_buf_head)
		goto err;

	/* create a list head, not a real region */
	if (!size)
		return reg;

	if (mm->has_iommu) {
		ret = dma_set_mask_and_coherent(mm->dev, DMA_BIT_MASK(mm->dma_mask));
		if (ret) {
			dev_err(reg->dev, "DMA set coherent mask failed (%d)!\n", ret);
			goto err;
		}
	}

	va = dma_alloc_attrs(reg->dev, reg->bytes, &reg->base_pa, GFP_KERNEL, reg->attrs);
	if (!va) {
		dev_err(reg->dev, "dma_alloc_attrs failed (bytes: 0x%llx, attrs %ld)\n",
			reg->bytes, reg->attrs);
		goto err;
	}
	reg->base_iova = reg->base_pa;
	reg->base_va = va;

	reg->locked = true;
	return reg;

err:
	aipu_mm_destroy_region(mm, reg);
	return NULL;
}

static struct aipu_mem_region_obj *aipu_mm_create_region_object(struct aipu_memory_manager *mm,
								enum aipu_mem_region_type type,
								u64 size, struct file *filp)
{
	struct aipu_mem_region_obj *obj = NULL;

	obj = kmem_cache_zalloc(mm->obj_cache, GFP_KERNEL);
	if (!obj)
		return NULL;

	obj->reg = aipu_mm_create_region(mm, obj, type, size);
	if (!obj->reg) {
		kmem_cache_free(mm->obj_cache, obj);
		return NULL;
	}

	obj->reg->filp = filp;
	INIT_LIST_HEAD(&obj->list);

	return obj;
}

static void aipu_mm_destroy_region_object(struct aipu_memory_manager *mm,
					  struct aipu_mem_region_obj *obj)
{
	struct aipu_mem_region *reg;

	if (obj) {
		reg = obj->reg;
		obj->reg = NULL;
		list_del_init(&obj->list);
		kmem_cache_free(mm->obj_cache, obj);
		if (reg) {
			reg->obj = NULL;
			reg->unlinked = true;
			aipu_mm_region_put(reg);
		}
	}
}

static int init_region_list(struct aipu_memory_manager *mm, struct aipu_mem_region_list *list)
{
	struct aipu_mem_region_obj *obj = NULL;

	obj = aipu_mm_create_region_object(mm, AIPU_MEM_REGION_TYPE_MEMORY, 0, NULL);
	if (!obj)
		return -ENOMEM;

	list->head = obj;
	return 0;
}

static int aipu_mm_alloc_in_region_no_lock(struct aipu_memory_manager *mm,
					   struct aipu_buf_request *buf_req,
					   struct aipu_mem_region *reg, struct file *filp,
					   struct aipu_tcb_buf **tbuf_alloc)
{
	unsigned long alloc_nr = 0;
	struct aipu_tcb_buf *tbuf = NULL;
	u64 dev_pa = 0;
	u32 dev_size = 0;

	/* filp == NULL means GM initialization or exit TCB allocation */
	if (!mm || !buf_req || !reg || !tbuf_alloc)
		return -EINVAL;

	if (buf_req->data_type == AIPU_MM_DATA_TYPE_TCB) {
		tbuf = create_tcb_buf(mm, reg);
		if (!tbuf)
			return -ENOMEM;
	}

	alloc_nr = ALIGN(buf_req->bytes, PAGE_SIZE) >> PAGE_SHIFT;
	dev_size = alloc_nr * PAGE_SIZE;
	dev_pa = reg->base_iova;

	if (tbuf) {
		/**
		 * when head/tail is updated in job manager, all the following fields
		 * should be updated together.
		 *
		 * NOTE: all the nodes of the TCB chain scheduled in a job should be within
		 * this buf!
		 */
		tbuf->head = dev_pa;
		tbuf->tail = tbuf->head + dev_size - sizeof(struct aipu_tcb);
		tbuf->tail_tcb = NULL;
		tbuf->dep_job_id = 0;
		tbuf->pinned = false;
		*tbuf_alloc = tbuf;
	}

	buf_req->desc.dev_offset = dev_pa;
	buf_req->desc.pa = dev_pa;
	buf_req->desc.bytes = dev_size;
	buf_req->desc.asid = buf_req->asid;
	buf_req->desc.region = reg->type;

	dev_dbg(reg->dev, "allocation in region done: asid %d iova 0x%llx, bytes 0x%llx, type %d\n",
		buf_req->asid, buf_req->desc.pa, buf_req->desc.bytes, buf_req->data_type);
	return 0;
}

static ssize_t aipu_gm_policy_sysfs_show(struct device *dev, struct device_attribute *attr,
					 char *buf)
{
	struct platform_device *p_dev = container_of(dev, struct platform_device, dev);
	struct aipu_priv *aipu = platform_get_drvdata(p_dev);
	struct aipu_memory_manager *mm;
	int policy;

	if (unlikely(!aipu || !aipu->is_init || !aipu->partitions))
		return -ENODEV;

	mm = &aipu->mm;
	mutex_lock(&mm->lock);
	policy = mm->gm_policy;
	mutex_unlock(&mm->lock);

	if (policy == AIPU_GM_POLICY_SHARED)
		return sysfs_emit(buf, "[%d] AIPU GM is shared by tasks of all QoS level.\n",
				  AIPU_GM_POLICY_SHARED);
	if (policy == AIPU_GM_POLICY_HALF_DIVIDED)
		return sysfs_emit(buf,
				  "[%d] GM is divided half-by-half for QoS slow & fast tasks.\n",
				  AIPU_GM_POLICY_HALF_DIVIDED);

	return sysfs_emit(buf, "[%d] AIPU has no GM (or GM is disabled).\n",
			  AIPU_GM_POLICY_NONE);
}

static ssize_t aipu_gm_policy_sysfs_store(struct device *dev, struct device_attribute *attr,
					  const char *buf, size_t count)
{
	struct platform_device *p_dev = container_of(dev, struct platform_device, dev);
	struct aipu_priv *aipu = platform_get_drvdata(p_dev);
	struct aipu_memory_manager *mm;
	unsigned int val;
	int ret;

	if (unlikely(!aipu || !aipu->is_init || !aipu->partitions))
		return -ENODEV;

	ret = kstrtouint(buf, 0, &val);
	if (ret || val > AIPU_GM_POLICY_HALF_DIVIDED) {
		dev_err(dev, "[sysfs] invalid GM policy: gm_policy should be 0/1/2\n");
		return -EINVAL;
	}

	mm = &aipu->mm;
	mutex_lock(&mm->lock);
	mm->gm_policy = (int)val;
	mutex_unlock(&mm->lock);

	return count;
}

void aipu_mm_create_sysfs_attrs(struct aipu_memory_manager *mm)
{
	if (!mm || mm->version < AIPU_ISA_VERSION_ZHOUYI_V3 || mm->gm_policy_attr)
		return;

	if (IS_ERR(aipu_common_create_attr(mm->dev, &mm->gm_policy_attr, "gm_policy", 0644,
					   aipu_gm_policy_sysfs_show,
					   aipu_gm_policy_sysfs_store))) {
		mm->gm_policy_attr = NULL;
		dev_err(mm->dev, "create gm_policy attr failed");
	}
}

void aipu_mm_destroy_sysfs_attrs(struct aipu_memory_manager *mm)
{
	if (!mm || !mm->gm_policy_attr)
		return;

	aipu_common_destroy_attr(mm->dev, &mm->gm_policy_attr);
	mm->gm_policy_attr = NULL;
}

/**
 * @aipu_init_mm() - initialize mm module during driver probe phase
 * @mm:      pointer to memory manager struct to be initialized
 * @p_dev:   pointer to the platform device struct
 * @version: AIPU ISA version
 *
 * Return: 0 on success and error code otherwise.
 */
int aipu_init_mm(struct aipu_memory_manager *mm, struct platform_device *p_dev, int version)
{
	int ret = 0;
	struct iommu_group *group = NULL;

	if (!mm || !p_dev)
		return -EINVAL;

	memset(mm, 0, sizeof(*mm));
	mm->version = version;
	mm->dev = &p_dev->dev;
	mutex_init(&mm->lock);
	mm->importer_bufs = devm_kzalloc(mm->dev, sizeof(*mm->importer_bufs), GFP_KERNEL);
	if (!mm->importer_bufs)
		return -ENOMEM;
	INIT_LIST_HEAD(&mm->importer_bufs->node);
	INIT_LIST_HEAD(&mm->wbufs);
	INIT_LIST_HEAD(&mm->slots);
	INIT_LIST_HEAD(&mm->buffer_list);
	INIT_LIST_HEAD(&mm->quarantined_buffers);
	INIT_LIST_HEAD(&mm->deferred_dmabufs);
	INIT_LIST_HEAD(&mm->deferred_fctxs);
	INIT_LIST_HEAD(&mm->deferred_buffers);
	INIT_LIST_HEAD(&mm->deferred_regions);
	atomic_set(&mm->deferred_reclaim_pending, 0);
	init_rwsem(&mm->dma_res_sem);
	mm->dma_res_writer = NULL;
	spin_lock_init(&mm->deferred_reclaim_lock);
	mm->dma_isolated = false;
	mm->hw_quiesced_for_teardown = false;
	mm->hw_dma_unquiesced = false;
	mm->buffer_tree = RB_ROOT;
	mm->v3_tcb_tree = RB_ROOT;
	mutex_init(&mm->buffer_mutex);
	spin_lock_init(&mm->asid_lock);
	mutex_init(&mm->wslot_lock);
	spin_lock_init(&mm->slock);
	spin_lock_init(&mm->shlock);
	mm->default_asid_base = 0;
	mm->default_asid_size = 0xC0000000;
	mm->valid_asid_cnt = 0;

	mm->obj_cache = kmem_cache_create("aipu_obj_cache", sizeof(struct aipu_mem_region_obj),
					  0, 0, NULL);
	mm->reg_cache = kmem_cache_create("aipu_reg_cache", sizeof(struct aipu_mem_region),
					  0, 0, NULL);
	mm->tbuf_cache = kmem_cache_create("aipu_tbuf_cache", sizeof(struct aipu_tcb_buf),
					   0, 0, NULL);
	mm->hold_tbuf_cache = kmem_cache_create("aipu_hold_tbuf_cache",
						sizeof(struct aipu_hold_tcb_buf),
						0, 0, NULL);
	if (!mm->obj_cache || !mm->reg_cache || !mm->tbuf_cache || !mm->hold_tbuf_cache) {
		ret = -ENOMEM;
		goto finish;
	}

	ret = init_region_list(mm, &mm->mem);
	if (ret)
		goto finish;

	if (version == AIPU_ISA_VERSION_ZHOUYI_V3) {
		mm->hold_tcb_head = kmem_cache_zalloc(mm->hold_tbuf_cache, GFP_KERNEL);
		if (!mm->hold_tcb_head) {
			ret = -ENOMEM;
			goto finish;
		}
		INIT_LIST_HEAD(&mm->hold_tcb_head->node);
		mm->hold_tcb_head->nums = 0;
		mm->hold_tcb_head->next_index = 0;
	}
	/**
	 * Device tree binding for Zhouyi V3:
	 *
	 *    gm-policy = <POLICY_NO>;
	 *
	 * where POLICY_NO should be one of the following values:
	 * 0: no GM;
	 * 1: GM is shared by all tasks in 1 cluster (by default if this attribute is not provided)
	 * 2: GM is divided half-by-half: for QoS slow & fast tasks, respectively
	 */
	if (version >= AIPU_ISA_VERSION_ZHOUYI_V3) {
		ret = device_property_read_u32(mm->dev, "gm-policy", &mm->gm_policy);
		if (ret || mm->gm_policy > AIPU_GM_POLICY_HALF_DIVIDED)
			mm->gm_policy = AIPU_GM_POLICY_SHARED;
		ret = 0;
		mm->gm_policy_attr = NULL;

		dev_info(mm->dev, "GM policy is %s",
			 mm->gm_policy == AIPU_GM_POLICY_SHARED ? "shared" : "half-by-half");
	} else {
		mm->gm_policy = AIPU_GM_POLICY_NONE;
		mm->gm_policy_attr = NULL;
	}

	group = iommu_group_get(mm->dev);
	if (group) {
		mm->has_iommu = true;
		if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3) {
			/*
			 * V3 + IOMMU: Allocate and attach an exclusive unmanaged
			 * IOMMU paging domain so the V3 custom IOVA allocator
			 * owns the device's entire translation space without
			 * interference from the default DMA-IOMMU allocator.
			 */
			ret = aipu_mm_v3_init_iova_domain(mm);
			if (ret) {
				dev_err(mm->dev, "V3: failed to init custom IOVA domain (%d)\n", ret);
			} else {
				mm->use_v3_custom_iova = true;
				mm->valid_asid_cnt = 4;
			}
		} else {
			mm->iommu_domain = iommu_get_domain_for_dev(mm->dev);
			mm->owns_iommu_domain = false;
			mm->valid_asid_cnt = 1;
		}
	}
	iommu_group_put(group);
	if (ret)
		goto finish;
	dev_info(mm->dev, "AIPU is%s behind an IOMMU.\n", mm->has_iommu ? "" : " not");

finish:
	if (ret)
		aipu_deinit_mm(mm);
	return ret;
}

/**
 * @aipu_deinit_mm() - de-initialize mm module while kernel module unloading
 * @mm: pointer to memory manager struct initialized in aipu_init_mm()
 */
int aipu_deinit_mm(struct aipu_memory_manager *mm)
{
	struct aipu_mem_region_obj *obj = NULL;
	struct aipu_mem_region_obj *next = NULL;

	aipu_mm_destroy_sysfs_attrs(mm);

	/*
	 * aipu_init_mm() creates hold_tbuf_cache unconditionally;
	 * a version guard here leaked it on non-V3.
	 */
	if (mm->hold_tbuf_cache) {
		aipu_mm_hold_tcb_buf_free(mm);
		/*
		 * hold_tcb_head is NULL when its allocation failed
		 * (or on non-V3); kmem_cache_free() does not accept NULL.
		 */
		if (mm->hold_tcb_head) {
			kmem_cache_free(mm->hold_tbuf_cache, mm->hold_tcb_head);
			mm->hold_tcb_head = NULL;
		}
		kmem_cache_destroy(mm->hold_tbuf_cache);
		mm->hold_tbuf_cache = NULL;
	}

	if (mm->mem.head) {
		list_for_each_entry_safe(obj, next, &mm->mem.head->list, list)
			aipu_mm_destroy_region_object(mm, obj);

		aipu_mm_destroy_region_object(mm, mm->mem.head);
		mm->mem.head = NULL;
	}

	aipu_mm_v3_deinit_iova_domain(mm);
	aipu_mm_drain_deferred_buffers(mm, true);
	if (mm->obj_cache) {
		kmem_cache_destroy(mm->obj_cache);
		mm->obj_cache = NULL;
	}
	if (mm->reg_cache) {
		kmem_cache_destroy(mm->reg_cache);
		mm->reg_cache = NULL;
	}
	if (mm->tbuf_cache) {
		kmem_cache_destroy(mm->tbuf_cache);
		mm->tbuf_cache = NULL;
	}
	mm->iommu_domain = NULL;
	return 0;
}

static int aipu_mm_direct_alloc(struct aipu_memory_manager *mm, struct aipu_buf_request *buf_req,
				struct file *filp, struct aipu_tcb_buf **tcb_alloc,
				struct aipu_mem_region_obj **out_obj, bool publish)
{
	int ret = 0;
	struct aipu_mem_region_obj *obj = NULL;
	struct aipu_tcb_buf *tcb = NULL;

	if (out_obj)
		*out_obj = NULL;

	obj = aipu_mm_create_region_object(mm, AIPU_MEM_REGION_TYPE_MEMORY, buf_req->bytes, filp);
	if (!obj || !obj->reg)
		return -ENOMEM;

	ret = aipu_mm_alloc_in_region_no_lock(mm, buf_req, obj->reg, filp, &tcb);
	if (ret) {
		ret = -ENOMEM;
		goto err;
	}

	if (publish) {
		mutex_lock(&mm->lock);
		list_add(&obj->list, &mm->mem.head->list);
		mutex_unlock(&mm->lock);
	}

	if (tcb_alloc)
		*tcb_alloc = tcb;
	if (out_obj)
		*out_obj = obj;
	return 0;

err:
	aipu_mm_destroy_region_object(mm, obj);
	return ret;
}

static bool aipu_mm_check_address_validity(struct aipu_memory_manager *mm,
					   struct aipu_buf_desc *desc)
{
	u64 asid_size = 0;
	u64 asid_base = 0;
	u64 remainder = 0;
	u64 lower_bound = 0;
	u64 upper_bound = 0;
	u64 desc_end = 0;
	u64 asid0_base = 0;
	u64 size_4G = 0x100000000ULL;
	u64 relative_offset;

	/* V3 with custom IOVA: check relative offset is within 3GB */
	if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 && mm->use_v3_custom_iova) {
		asid_base = aipu_mm_get_asid_base(mm, desc->asid);
		
		/* Check pa is in valid ASID range */
		if (desc->pa < asid_base ||
		    desc->pa >= asid_base + mm->asid_iova[desc->asid].iova_size) {
			dev_err(mm->dev, "V3: pa 0x%llx outside ASID %d range [0x%llx, 0x%llx)\n",
				desc->pa, desc->asid, asid_base,
				asid_base + mm->asid_iova[desc->asid].iova_size);
			return false;
		}
		
		/* Check relative offset within 3GB */
		relative_offset = desc->pa - asid_base;
		if (relative_offset >= 0xC0000000ULL) {
			dev_err(mm->dev, "V3: relative offset 0x%llx >= 3GB\n", relative_offset);
			return false;
		}
		
		/* Check doesn't cross 3GB boundary */
		if (relative_offset + desc->bytes > 0xC0000000ULL) {
			dev_err(mm->dev, "V3: buffer crosses 3GB boundary\n");
			return false;
		}
		
		return true;
	}

	/* Original V3 fallback mode */
	if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3) {
		remainder = desc->pa % size_4G;
		if ((remainder + desc->bytes) >= size_4G)
			return false;
	}

	asid_size = aipu_mm_get_asid_size(mm, desc->asid);
	if (asid_size <= SZ_2G)
		return true;

	asid_base = aipu_mm_get_asid_base(mm, desc->asid);
	if (mm->version >= AIPU_ISA_VERSION_ZHOUYI_V3) {
		lower_bound = asid_base + size_4G - SZ_1G;
		upper_bound = asid_base + size_4G;

			if (desc->asid > AIPU_BUF_ASID_0) {
				asid0_base = aipu_mm_get_asid_base(mm, AIPU_BUF_ASID_0);
				if (asid0_base != asid_base)
					lower_bound += SZ_512M;
			}

		desc_end = desc->pa + desc->bytes;
		if (desc->pa < upper_bound && desc_end >= lower_bound)
			return false;
	}

	return true;
}

/**
 * @aipu_mm_alloc() - alloc memory buffer for user request
 * @mm:      pointer to memory manager struct initialized in aipu_init_mm()
 * @buf_req: pointer to buffer request struct from userland
 * @filp:    pointer to the file struct
 *
 * Return: 0 on success and error code otherwise.
 */
static int aipu_mm_alloc_internal(struct aipu_memory_manager *mm, struct aipu_buf_request *buf_req,
				  struct aipu_buf_request __user *ureq, struct file *filp)
{
	int ret = 0;
	unsigned long flags;
	struct aipu_tcb_buf *tbuf = NULL;
	struct aipu_mem_region_obj *obj = NULL;
	bool allocated = false;
	bool defer_publish = (ureq != NULL);

	if (!mm || !buf_req)
		return -EINVAL;

	if (!buf_req->bytes || !is_power_of_2(buf_req->align_in_page) ||
	    buf_req->asid >= ZHOUYI_ASID_COUNT) {
		dev_err(mm->dev, "[malloc] invalid alloc request: bytes 0x%llx, align %u, asid %u",
			buf_req->bytes, buf_req->align_in_page, buf_req->asid);
		return -EINVAL;
	}

	if (buf_req->region >= AIPU_MEM_REGION_TYPE_MAX) {
		dev_err(mm->dev, "[malloc] invalid alloc request: region type %d",
			buf_req->region);
		return -EINVAL;
	}

	/* V3 with custom IOVA: use dedicated IOVA allocation */
	if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 &&
	    mm->use_v3_custom_iova)
		return aipu_alloc_dma_iova_phy_user(mm, buf_req, ureq, filp);

	/* Keep direct-alloc region unpublished until validity & copyout succeed. */
	ret = aipu_mm_direct_alloc(mm, buf_req, filp, &tbuf, &obj, !defer_publish);
	allocated = !ret;

	if (tbuf) {
		spin_lock_irqsave(&mm->slock, flags);
		list_add_tail(&tbuf->node, &tbuf->reg->tcb_buf_head->node);
		spin_unlock_irqrestore(&mm->slock, flags);
	}

	if (!ret && allocated && mm->version >= AIPU_ISA_VERSION_ZHOUYI_V3 &&
	    !aipu_mm_check_address_validity(mm, &buf_req->desc)) {
		if (defer_publish) {
			aipu_dma_res_write_lock(mm);
			aipu_mm_destroy_region_object(mm, obj);
			aipu_dma_res_write_unlock(mm);
		} else {
			aipu_dma_res_write_lock(mm);
			aipu_mm_free(mm, &buf_req->desc, filp, true);
			aipu_dma_res_write_unlock(mm);
		}
		allocated = false;
		ret = -ENOMEM;
	}

	if (!ret && allocated && defer_publish) {
		if (copy_to_user(ureq, buf_req, sizeof(*buf_req))) {
			aipu_dma_res_write_lock(mm);
			aipu_mm_destroy_region_object(mm, obj);
			aipu_dma_res_write_unlock(mm);
			allocated = false;
			ret = -EFAULT;
		} else {
			mutex_lock(&mm->lock);
			list_add(&obj->list, &mm->mem.head->list);
			mutex_unlock(&mm->lock);
		}
	}

	if (!allocated) {
		dev_err(mm->dev,
			"failed allocating: asid %d iova 0x%llx, bytes 0x%llx,"
			" page align %d, type %d\n",
			buf_req->asid, buf_req->desc.pa,
			buf_req->bytes, buf_req->align_in_page,
			buf_req->data_type);
	} else {
		dev_dbg(mm->dev,
			"allocate done: asid %d iova 0x%llx, type %d, "
			"bytes 0x%llx (al %d, rg %d)\n",
			buf_req->asid, buf_req->desc.pa, buf_req->data_type,
			buf_req->bytes, buf_req->align_in_page,
			buf_req->desc.region);
	}
	return ret;
}

int aipu_mm_alloc(struct aipu_memory_manager *mm, struct aipu_buf_request *buf_req,
		  struct file *filp)
{
	return aipu_mm_alloc_internal(mm, buf_req, NULL, filp);
}

static int aipu_mm_direct_free(struct aipu_memory_manager *mm, struct aipu_mem_region *reg,
			       bool unlock)
{
	struct aipu_tcb_buf *tbuf = NULL;
	u64 iova = 0;

	if (!mm || !reg)
		return -EINVAL;

	if (unlock)
		reg->locked = false;
	else if (reg->locked)
		return DEFERRED_FREE;

	iova = reg->base_iova;

	/* do not return tbuf for deferred free cases */
	tbuf = aipu_mm_find_tbuf_in_region_no_lock(mm, reg, iova);
	if (tbuf && (tbuf->dep_job_id || tbuf->pinned)) {
		dev_info(reg->dev, "deferred free (direct) TCB: iova 0x%llx\n", iova);
		return DEFERRED_FREE;
	}

	/* do free */
	aipu_mm_destroy_region_object(mm, reg->obj);

	dev_dbg(mm->dev, "direct free done: iova 0x%llx\n", iova);
	return 0;
}

/**
 * @aipu_mm_free() - free buffer allocated by aipu_mm_alloc()
 * @mm:   pointer to memory manager struct initialized in aipu_init_mm()
 * @buf:  pointer to the buffer descriptor to be released
 * @filp: pointer to the file struct
 * @unlock: unlock the page or not
 *
 * Return: 0 on success and error code otherwise.
 */
int aipu_mm_free(struct aipu_memory_manager *mm, struct aipu_buf_desc *buf, struct file *filp,
		 bool unlock)
{
	int ret = 0;
	struct aipu_mem_region *reg = NULL;

	if (!mm || !buf)
		return -EINVAL;

	/* V3 Custom IOVA: use dedicated free path */
	if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 && 
	    mm->has_iommu && mm->use_v3_custom_iova) {
		return aipu_free_dma_iova_phy(mm, buf, filp);
	}

	mutex_lock(&mm->lock);
	reg = aipu_mm_get_region_locked(mm, buf->pa, filp, true);
	if (!reg) {
		mutex_unlock(&mm->lock);
		return -EINVAL;
	}
	ret = aipu_mm_direct_free(mm, reg, unlock);
	mutex_unlock(&mm->lock);
	aipu_mm_region_put(reg);

	if (ret == DEFERRED_FREE)
		ret = 0;

	return ret;
}

static void tensor_dcache_inval_poc(void *start, void *end) {
    uintptr_t line_size, addr_start, addr_end, tmp;

    line_size = cache_line_size();
    tmp = line_size - 1;

    addr_start = (uintptr_t)start;
    addr_end = (uintptr_t)end;

    if (addr_end & tmp) {
        addr_end &= ~tmp;
        __asm__ __volatile__("dc civac, %0" : : "r" (addr_end) : "memory");
    }

    if (addr_start & tmp) {
        addr_start &= ~tmp;
        __asm__ __volatile__("dc civac, %0" : : "r" (addr_start) : "memory");
        addr_start += line_size;
    }

    while (addr_start < addr_end) {
        __asm__ __volatile__("dc ivac, %0" : : "r" (addr_start) : "memory");
        addr_start += line_size;
    }

    __asm__ __volatile__("dsb sy" : : : "memory");
}

static void tensor_flush_dcache_range(void *start, void *end) {
	uintptr_t addr_start, addr_end;
	const uint64_t line_size = cache_line_size();

	addr_start = (uintptr_t)start;
	addr_end = (uintptr_t)end;

	// make sure addr_start and addr_end are cache line aligned
	addr_start = addr_start & ~(line_size - 1);
	addr_end = (addr_end + line_size - 1) & ~(line_size - 1);

	while (addr_start < addr_end) {
		__asm__ volatile ("dc cvac, %0" : : "r" (addr_start) : "memory");
        addr_start += line_size;
	}

	// Ensure all cache operations complete
	__asm__ volatile ("dsb sy" : : : "memory");

}

/**
 * aipu_mm_v3_block_pages_cmo_nb() - CPU cache maintenance over part of a block
 * @mm:     the memory manager
 * @block:  the physical block
 * @offset: byte offset into the block to start at
 * @size:   bytes to cover (clamped to the block)
 * @invalidate: invalidate without cleaning first, rather than clean+invalidate
 *
 * Through the LINEAR map (page_address), which is the one cacheable alias these
 * pages have. WITHOUT a completion barrier: every caller issues exactly one
 * after its last block, which is why this and aipu_mm_v3_flush_block_pages_nb
 * share it rather than emitting a full-system dsb per 4KB page.
 *
 * The user mapping is Normal-NC and the kernel vmap alias
 * is pgprot_writecombine (Normal-NC), so maintaining either -- which is what the BUF_CACHE
 * ioctl pair did until now -- is a no-op, and that is why they "made no
 * difference" wherever they were tried.
 *
 * It is not a no-op on the linear map, and the difference is a live defect: a
 * CLEAN stale line for these physical addresses survives in the CPU hierarchy
 * (the allocator's zeroing populates it, and the linear map is speculatively
 * accessible thereafter), and the host's non-cacheable reads are served from it
 * for as long as it lives -- measured alive 50 ms after the job completed, and
 * surviving a second read of the same bytes. Invalidating is what clears it;
 * cleaning alone does nothing, which is how we know the line is clean.
 *
 * Return: 0, or -EOPNOTSUPP if this arch registered no maintenance op -- never
 * a silent success, which is the failure mode this replaces.
 */
static int aipu_mm_v3_block_pages_cmo_nb(struct aipu_memory_manager *mm,
					 struct aipu_phy_block *block,
					 u64 offset, u64 size, bool invalidate)
{
	void (*op)(void *, size_t);
	u32 first, last, i;

	if (invalidate)
		op = aipu_invalidate_range_nb ? aipu_invalidate_range_nb :
						mm->cache_ops.invalidate_range;
	else
		op = mm->cache_ops.flush_range_nb ? mm->cache_ops.flush_range_nb :
						    mm->cache_ops.flush_range;
	if (!op)
		return -EOPNOTSUPP;
	if (!block->pages)
		return 0;

	if (offset >= block->size)
		return 0;
	size = min(size, block->size - offset);
	if (!size)
		return 0;

	first = offset >> PAGE_SHIFT;
	last = (offset + size - 1) >> PAGE_SHIFT;
	if (last >= block->page_count)
		last = block->page_count - 1;

	for (i = first; i <= last; i++) {
		void *va = page_address(block->pages[i]);

		if (va)
			op(va, PAGE_SIZE);
	}

	return 0;
}

/* The two above, each with the single trailing barrier its caller owes. */
static int aipu_mm_v3_block_flush(struct aipu_memory_manager *mm,
				  struct aipu_phy_block *block, u64 offset, u64 size)
{
	int ret = aipu_mm_v3_block_pages_cmo_nb(mm, block, offset, size, false);

	if (!ret && mm->cache_ops.flush_barrier)
		mm->cache_ops.flush_barrier();
	return ret;
}

static int aipu_mm_v3_block_invalidate(struct aipu_memory_manager *mm,
				       struct aipu_phy_block *block, u64 offset, u64 size)
{
	int ret = aipu_mm_v3_block_pages_cmo_nb(mm, block, offset, size, true);

	if (!ret && mm->cache_ops.flush_barrier)
		mm->cache_ops.flush_barrier();
	return ret;
}

int aipu_mm_sync_pages(struct aipu_memory_manager *mm, struct page **pages, u32 page_count,
		       enum dma_data_direction dir, bool for_cpu)
{
	void (*op)(void *, size_t) = NULL;
	u32 i;

	if (!mm)
		return -EINVAL;
	if (!pages || !page_count)
		return 0;

	if (for_cpu) {
		if (dir == DMA_TO_DEVICE)
			return 0;
		if (dir == DMA_FROM_DEVICE)
			op = aipu_invalidate_range_nb ? aipu_invalidate_range_nb :
							mm->cache_ops.invalidate_range;
		else
			op = mm->cache_ops.flush_range_nb ? mm->cache_ops.flush_range_nb :
							    mm->cache_ops.flush_range;
	} else {
		if (dir == DMA_FROM_DEVICE)
			return 0;
		op = mm->cache_ops.flush_range_nb ? mm->cache_ops.flush_range_nb :
						    mm->cache_ops.flush_range;
	}

	if (!op)
		return -EOPNOTSUPP;

	for (i = 0; i < page_count; i++) {
		void *va = pages[i] ? page_address(pages[i]) : NULL;

		if (va)
			op(va, PAGE_SIZE);
		if ((i & 0xff) == 0xff)
			cond_resched();
	}

	if (mm->cache_ops.flush_barrier)
		mm->cache_ops.flush_barrier();

	return 0;
}

/**
 * @aipu_mm_cache_flush() - invald buffer allocated by aipu_mm_alloc()
 * @mm:   pointer to memory manager struct initialized in aipu_init_mm()
 * @buf:  pointer to the buffer descriptor to be invalid
 *
 * Return: 0 on success and error code otherwise.
 */
int aipu_mm_cache_flush(struct aipu_memory_manager *mm, struct aipu_buf_desc *buf, struct file *filp)
{
	int ret = 0;
	struct aipu_mem_region *reg = NULL;
	struct aipu_iova_buffer *buffer = NULL;
	struct aipu_phy_block *block = NULL;
	u64 iova = 0;
	u32 asid = 0;

	if (!mm || !buf)
		return -EINVAL;

	/* V3 custom IOVA */
	if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 &&
	    mm->has_iommu && mm->use_v3_custom_iova) {
		buffer = aipu_mm_v3_get_owned_buffer_by_pa(mm, buf->pa, filp, &iova, &asid);
		if (!buffer) {
			dev_dbg(mm->dev, "V3: cache_flush no owned buffer for pa 0x%llx\n",
				buf->pa);
			return -EINVAL;
		}

		ret = -EINVAL;
		mutex_lock(&buffer->phy_mutex);
		list_for_each_entry(block, &buffer->phy_blocks, list) {
			if (iova >= block->iova_start &&
			    iova < block->iova_start + block->size) {
				ret = aipu_mm_v3_block_flush(mm, block,
							     iova - block->iova_start,
							     buf->bytes);
				break;
			}
		}
		mutex_unlock(&buffer->phy_mutex);
		aipu_mm_v3_buffer_put(buffer);
		if (ret == -EINVAL)
			dev_dbg(mm->dev, "V3: cache_flush no owned block for pa 0x%llx\n",
				buf->pa);
		return ret;
	}

	reg = aipu_mm_get_region(mm, buf->pa, filp, true);
	if (!reg) {
		dev_err(mm->dev, "The region of buf->pa 0x%llx not found\n", buf->pa);
		return -EINVAL;
	}

	if (mm->has_iommu && reg->base_va)
		tensor_flush_dcache_range(reg->base_va, (void *)reg->base_va + reg->bytes);
	aipu_mm_region_put(reg);

	return ret;
}

/**
 * @aipu_mm_cache_invalid() - invald buffer allocated by aipu_mm_alloc()
 * @mm:   pointer to memory manager struct initialized in aipu_init_mm()
 * @buf:  pointer to the buffer descriptor to be invalid
 *
 * Return: 0 on success and error code otherwise.
 */
int aipu_mm_cache_invalid(struct aipu_memory_manager *mm, struct aipu_buf_desc *buf, struct file *filp)
{
	int ret = 0;
	struct aipu_mem_region *reg = NULL;
	struct aipu_iova_buffer *buffer = NULL;
	struct aipu_phy_block *block = NULL;
	u64 iova = 0;
	u32 asid = 0;

	if (!mm || !buf)
		return -EINVAL;

	/* V3 custom IOVA */
	if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 &&
	    mm->has_iommu && mm->use_v3_custom_iova) {
		buffer = aipu_mm_v3_get_owned_buffer_by_pa(mm, buf->pa, filp, &iova, &asid);
		if (!buffer) {
			dev_dbg(mm->dev, "V3: cache_invalid no owned buffer for pa 0x%llx\n",
				buf->pa);
			return -EINVAL;
		}

		ret = -EINVAL;
		mutex_lock(&buffer->phy_mutex);
		list_for_each_entry(block, &buffer->phy_blocks, list) {
			if (iova >= block->iova_start &&
			    iova < block->iova_start + block->size) {
				ret = aipu_mm_v3_block_invalidate(mm, block,
								  iova - block->iova_start,
								  buf->bytes);
				break;
			}
		}
		mutex_unlock(&buffer->phy_mutex);
		aipu_mm_v3_buffer_put(buffer);
		if (ret == -EINVAL)
			dev_dbg(mm->dev, "V3: cache_invalid no owned block for pa 0x%llx\n",
				buf->pa);
		return ret;
	}

	reg = aipu_mm_get_region(mm, buf->pa, filp, true);
	if (!reg) {
		dev_err(mm->dev, "The region of buf->pa 0x%llx not found\n", buf->pa);
		return -EINVAL;
	}

	if (mm->has_iommu && reg->base_va)
		tensor_dcache_inval_poc(reg->base_va, (void *)reg->base_va + reg->bytes);
	aipu_mm_region_put(reg);

	return ret;
}

/**
 * @aipu_mm_free_buffers() - free all the buffers allocated from one fd
 * @mm:   pointer to memory manager struct initialized in aipu_init_mm()
 * @filp: pointer to the file struct
 */
void aipu_mm_free_buffers(struct aipu_memory_manager *mm, struct file *filp)
{
	struct aipu_mem_region_obj *obj = NULL;
	struct aipu_mem_region_obj *next = NULL;

	/* V3 custom IOVA cleanup */
	if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 && 
	    mm->has_iommu && mm->use_v3_custom_iova) {
		aipu_mm_v3_free_buffers_by_filp(mm, filp);
		return;
	}

	mutex_lock(&mm->lock);
	list_for_each_entry_safe(obj, next, &mm->mem.head->list, list) {
		if (obj->reg->filp == filp)
			aipu_mm_direct_free(mm, obj->reg, true);
			/* --- reg should not be used below --- */
	}
	mutex_unlock(&mm->lock);
}

/*
 * Re-assign ownership of a closing file's buffers and weight slots to a unique
 * live tag (the closing aipu_file_ctx) while orphaned hardware jobs finish.
 */
void aipu_mm_retag_filp(struct aipu_memory_manager *mm, struct file *old_filp,
			struct file *new_tag)
{
	struct aipu_iova_buffer *buffer;
	struct aipu_slot *sl;
	struct aipu_wbuf *w;
	struct aipu_mem_region_obj *obj;

	if (!mm || !old_filp || !new_tag)
		return;

	if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 &&
	    mm->has_iommu && mm->use_v3_custom_iova) {
		mutex_lock(&mm->buffer_mutex);
		list_for_each_entry(buffer, &mm->buffer_list, node) {
			if (buffer->filp == old_filp)
				buffer->filp = new_tag;
		}
		mutex_unlock(&mm->buffer_mutex);

		if (mm->slots.next) {
			mutex_lock(&mm->wslot_lock);
			list_for_each_entry(sl, &mm->slots, node) {
				if (sl->filp == old_filp)
					sl->filp = new_tag;
			}
			list_for_each_entry(w, &mm->wbufs, node) {
				if (w->filp == old_filp)
					w->filp = new_tag;
			}
			mutex_unlock(&mm->wslot_lock);
		}
		return;
	}

	if (mm->mem.head) {
		mutex_lock(&mm->lock);
		list_for_each_entry(obj, &mm->mem.head->list, list) {
			if (obj->reg && obj->reg->filp == old_filp)
				obj->reg->filp = new_tag;
		}
		mutex_unlock(&mm->lock);
	}
}

static int aipu_vma_map_pages(struct vm_area_struct *vma, struct page **pages,
				unsigned long num)
{
	unsigned long count = vma_pages(vma);
	unsigned long uaddr = vma->vm_start;
	unsigned long offset = vma->vm_pgoff;
	int ret, i;

	/* Fail if the user requested offset is beyond the end of the object */
	if (offset >= num)
		return -ENXIO;

	/* Fail if the user requested size exceeds available object size */
	if (count > num - offset)
		return -ENXIO;

	for (i = 0; i < count; i++) {
		ret = vm_insert_page(vma, uaddr, pages[offset + i]);
		if (ret < 0)
			return ret;
		uaddr += PAGE_SIZE;
	}

	return 0;
}

static void aipu_region_vm_open(struct vm_area_struct *vma)
{
	struct aipu_mem_region *reg = vma->vm_private_data;

	if (reg)
		kref_get(&reg->kref);
}

static void aipu_region_vm_close(struct vm_area_struct *vma)
{
	struct aipu_mem_region *reg = vma->vm_private_data;

	if (reg) {
		vma->vm_private_data = NULL;
		aipu_mm_region_put(reg);
	}
}

static const struct vm_operations_struct aipu_region_vm_ops = {
	.open = aipu_region_vm_open,
	.close = aipu_region_vm_close,
};

/**
 * @aipu_mm_mmap_buf() - mmap an allocated buffer for user thread
 * @mm: pointer to memory manager struct initialized in aipu_init_mm()
 * @vma: pointer to the vm_area_struct
 * @filp: pointer to the file struct
 *
 * Return: 0 on success and error code otherwise.
 */
int aipu_mm_mmap_buf(struct aipu_memory_manager *mm, struct vm_area_struct *vma, struct file *filp)
{
	int ret = 0;
	dma_addr_t iova = 0;
	struct aipu_mem_region *reg = NULL;
	struct aipu_phy_block *block = NULL;
	dma_addr_t dev_pa;
	u32 asid;

	if (!mm || !vma)
		return -EINVAL;

	if (vma->vm_pgoff > (U64_MAX >> PAGE_SHIFT))
		return -EINVAL;

	dev_pa = (dma_addr_t)((u64)vma->vm_pgoff << PAGE_SHIFT);
	if ((u64)dev_pa >= AIPU_WBUF_MMAP_BASE)		/* a zero-copy weight buffer, not an NPU-view address */
		return aipu_wbuf_mmap(mm, vma, filp);

	vm_flags_set(vma, VM_IO);
	vma->vm_page_prot = pgprot_dmacoherent(vma->vm_page_prot);

	/* V3 custom IOVA: dev_pa is NPU view, convert to IOVA */
	if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 && 
	    mm->has_iommu && mm->use_v3_custom_iova) {
		struct aipu_iova_buffer *buffer;
		bool found = false;

		buffer = aipu_mm_v3_get_owned_buffer_by_pa(mm, dev_pa, filp, &iova, &asid);
		if (!buffer) {
			dev_err(mm->dev, "V3 mmap: no owned buffer for pa 0x%llx\n", dev_pa);
			return -EINVAL;
		}

		mutex_lock(&buffer->phy_mutex);
		list_for_each_entry(block, &buffer->phy_blocks, list) {
			if (iova >= block->iova_start &&
			    iova < block->iova_start + block->size) {
				vma->vm_pgoff = (iova - block->iova_start) >> PAGE_SHIFT;
				ret = aipu_vma_map_pages(vma, block->pages, block->page_count);
				found = true;
				break;
			}
		}
		mutex_unlock(&buffer->phy_mutex);
		aipu_mm_v3_buffer_put(buffer);

		if (!found) {
			dev_err(mm->dev, "V3 mmap: no owned block for pa 0x%llx\n", dev_pa);
			vma->vm_pgoff = dev_pa >> PAGE_SHIFT;
			return -EINVAL;
		}
		if (ret)
			dev_err(mm->dev, "V3 mmap failed at pa 0x%llx (ret = %d)", dev_pa, ret);
	} else {
		if (vma->vm_ops || vma->vm_private_data)
			return -EINVAL;
		iova = dev_pa;
		reg = aipu_mm_get_region(mm, iova, filp, true);
		if (!reg)
			return -EINVAL;
		vma->vm_pgoff = (iova - reg->base_iova) >> PAGE_SHIFT;
		ret = dma_mmap_attrs(reg->dev, vma, reg->base_va, reg->base_pa,
				     reg->bytes, reg->attrs);
		if (ret) {
			dev_err(mm->dev, "dma_mmap_attrs failed at iova 0x%llx (ret = %d)",
				iova, ret);
			aipu_mm_region_put(reg);
		} else {
			/*
			 * Transfer our region kref to the VMA so explicit FREE_BUF
			 * cannot invoke dma_free_attrs() while any VMA survives.
			 * Never permit a mapping to succeed without VMA-owned
			 * reg->kref lifetime management.
			 */
			if (unlikely(vma->vm_ops || vma->vm_private_data)) {
				dev_err(mm->dev,
					"dma_mmap_attrs populated VMA ops/private_data; refusing unowned mapping\n");
				if (vma->vm_flags & VM_PFNMAP)
#ifdef AIPU_HAVE_ZAP_SPECIAL_VMA_RANGE
					zap_special_vma_range(vma, vma->vm_start,
							      vma->vm_end - vma->vm_start);
#else
					zap_vma_ptes(vma, vma->vm_start,
						     vma->vm_end - vma->vm_start);
#endif
				if (vma->vm_ops && vma->vm_ops->close)
					vma->vm_ops->close(vma);
				vma->vm_ops = NULL;
				vma->vm_private_data = NULL;
				aipu_mm_region_put(reg);
				ret = -EOPNOTSUPP;
			} else {
				vma->vm_private_data = reg;
				vma->vm_ops = &aipu_region_vm_ops;
			}
		}
	}

	vma->vm_pgoff = dev_pa >> PAGE_SHIFT;

	return ret;
}

/**
 * @aipu_mm_link_tcb_htbuf_snap() - link a TCB list to the tail of an existing TCB list.
 * @mm:           pointer to memory manager struct initialized in aipu_init_mm()
 * @prev_tail:    address of the tail TCB of a previous TCB list to be linked
 * @next_head_32: head address of the next TCB list
 * @next_job_id:  Job ID of the next TCB list
 *
 * Return: 0 on success and error code otherwise.
 */
int aipu_mm_link_tcb_htbuf_snap(struct aipu_memory_manager *mm,
				struct aipu_hold_tcb_buf *prev_htbuf,
				struct aipu_hold_tcb_buf *curr_htbuf,
				u32 next_head_32, int next_job_id,
				struct aipu_hold_tcb_link_snap *snap)
{
	unsigned long flags;
	int ret = 0;
	u32 temp = 0;

	if (!mm || !prev_htbuf)
		return -EFAULT;

	if (snap)
		memset(snap, 0, sizeof(*snap));

	spin_lock_irqsave(&mm->shlock, flags);
	if (!prev_htbuf->hold_tcb) {
		dev_err(mm->dev, "hold TCB was not set before linking it");
		spin_unlock_irqrestore(&mm->shlock, flags);
		return -EFAULT;
	}
	if (snap) {
		snap->prev_htbuf = prev_htbuf;
		snap->prev_tcb_next = prev_htbuf->hold_tcb->next;
		snap->prev_tcb_flag = prev_htbuf->hold_tcb->flag;
		snap->prev_next_head = prev_htbuf->next_head;
		snap->prev_status = prev_htbuf->status;
		if (curr_htbuf) {
			snap->curr_prev_hold_tcb = curr_htbuf->prev_hold_tcb;
			snap->curr_prev_htbuf = curr_htbuf->prev_htbuf;
		}
		snap->linked = true;
	}

	prev_htbuf->hold_tcb->next = next_head_32;
	dma_wmb();
	prev_htbuf->hold_tcb->flag &= ~TCB_FLAG_END_TYPE_GRID_END;
	dma_wmb();
	temp = prev_htbuf->hold_tcb->next;
	prev_htbuf->next_head = next_head_32;
	if (prev_htbuf->status == AIPU_MEM_HOLD_TYPE_LINK_PREV)
		prev_htbuf->status = AIPU_MEM_HOLD_TYPE_LINKED;
	else if (prev_htbuf->status == AIPU_MEM_HOLD_TYPE_IDLE)
		prev_htbuf->status = AIPU_MEM_HOLD_TYPE_LINK_NEXT;
	else
		dev_info(mm->dev, "ABNORMAL STATUS link hold tcb index %llu status %d\n",
			 prev_htbuf->index, prev_htbuf->status);

	if (curr_htbuf) {
		curr_htbuf->prev_hold_tcb = prev_htbuf->head;
		curr_htbuf->prev_htbuf = prev_htbuf;
	}

	dev_dbg(mm->dev, "new tcb task link prev htcb index %llu status %d\n",
		prev_htbuf->index, prev_htbuf->status);

	spin_unlock_irqrestore(&mm->shlock, flags);
	return ret;
}

void aipu_mm_rollback_link_htbuf_snap(struct aipu_memory_manager *mm,
				      struct aipu_hold_tcb_buf *curr_htbuf,
				      const struct aipu_hold_tcb_link_snap *snap)
{
	unsigned long flags;
	struct aipu_hold_tcb_buf *prev_htbuf;

	if (!mm || !snap || !snap->linked)
		return;

	spin_lock_irqsave(&mm->shlock, flags);
	prev_htbuf = snap->prev_htbuf;
	if (prev_htbuf && prev_htbuf->hold_tcb) {
		prev_htbuf->hold_tcb->flag = snap->prev_tcb_flag;
		dma_wmb();
		prev_htbuf->hold_tcb->next = snap->prev_tcb_next;
		dma_wmb();
		prev_htbuf->next_head = snap->prev_next_head;
		prev_htbuf->status = snap->prev_status;
	}
	if (curr_htbuf) {
		curr_htbuf->prev_hold_tcb = snap->curr_prev_hold_tcb;
		curr_htbuf->prev_htbuf = snap->curr_prev_htbuf;
	}
	spin_unlock_irqrestore(&mm->shlock, flags);
}

int aipu_mm_link_tcb(struct aipu_memory_manager *mm, u64 prev_tail, u32 next_head_32,
		     int next_job_id)
{
	struct aipu_hold_tcb_buf *htbuf = aipu_mm_get_hold_htbuf(mm, prev_tail);

	if (!htbuf)
		return -EFAULT;
	return aipu_mm_link_tcb_htbuf_snap(mm, htbuf, NULL, next_head_32, next_job_id, NULL);
}

static struct aipu_hold_tcb_buf *
aipu_mm_get_hold_htbuf_no_lock(struct aipu_memory_manager *mm, u64 hold_tcb_pa)
{
	struct aipu_hold_tcb_buf *htbuf = NULL;

	if (!mm || !mm->hold_tcb_head)
		return NULL;

	list_for_each_entry(htbuf, &mm->hold_tcb_head->node, node) {
		if (htbuf->head == hold_tcb_pa)
			return htbuf;
	}
	return NULL;
}

int aipu_mm_unlink_tcb_htbuf(struct aipu_memory_manager *mm, struct aipu_hold_tcb_buf *htbuf)
{
	struct aipu_tcb_buf *tbuf = NULL;
	struct aipu_tcb *prev_tail_tcb = NULL;
	struct aipu_hold_tcb_buf *prev_htbuf = NULL;
	unsigned long flags;
	int ret = 0;
	u32 temp = 0;
	int prev_status = -1;
	u64 prev_index = 0;

	if (!mm || !htbuf)
		return -EINVAL;

	spin_lock_irqsave(&mm->shlock, flags);

	if (!htbuf->hold_tcb) {
		dev_err(mm->dev, "hold TCB was not set before unlinking it");
		ret = -EINVAL;
		goto unlock;
	}

	if (htbuf->prev_hold_tcb != 0) {
		prev_htbuf = htbuf->prev_htbuf;
		if (!prev_htbuf || prev_htbuf->head != htbuf->prev_hold_tcb)
			prev_htbuf = aipu_mm_get_hold_htbuf_no_lock(mm, htbuf->prev_hold_tcb);
		if (!prev_htbuf || !prev_htbuf->hold_tcb) {
			dev_err(mm->dev,
				"unlink: invalid prev hold chain (prev_pa 0x%llx hold idx %llu)\n",
				htbuf->prev_hold_tcb, htbuf->index);
			ret = -EINVAL;
			goto unlock;
		}
	}

	tbuf = htbuf->prev_tbuf;
	prev_tail_tcb = htbuf->prev_tail_tcb;
	if (!tbuf || !prev_tail_tcb) {
		dev_err(mm->dev,
			"unlink: prev_tbuf or prev_tail_tcb is NULL (hold idx %llu)\n",
			htbuf->index);
		ret = -EINVAL;
		goto unlock;
	}

	if (prev_htbuf) {
		prev_htbuf->hold_tcb->next = 0;
		dma_wmb();
		temp = prev_htbuf->hold_tcb->next;
		if (prev_htbuf->status == AIPU_MEM_HOLD_TYPE_LINK_NEXT) {
			prev_htbuf->status = AIPU_MEM_HOLD_TYPE_IDLE;
		} else if (prev_htbuf->status == AIPU_MEM_HOLD_TYPE_LINKED) {
			prev_htbuf->status = AIPU_MEM_HOLD_TYPE_LINK_PREV;
		} else {
			dev_info(mm->dev, "ABNORMAL UNLINK PREV HOLD TCB STATUS %d\n",
				 prev_htbuf->status);
		}
		htbuf->prev_hold_tcb = 0;
		htbuf->prev_htbuf = NULL;
		prev_status = prev_htbuf->status;
		prev_index = prev_htbuf->index;
	}

	prev_tail_tcb->next = 0;
	dma_wmb();
	temp = prev_tail_tcb->next;
	htbuf->prev_head = 0;
	htbuf->prev_tail = 0;
	htbuf->prev_tail_tcb = NULL;
	htbuf->prev_tbuf = NULL;
	htbuf->job_bound = false;

	if (htbuf->status == AIPU_MEM_HOLD_TYPE_LINKED)
		htbuf->status = AIPU_MEM_HOLD_TYPE_LINK_NEXT;
	else if (htbuf->status == AIPU_MEM_HOLD_TYPE_LINK_PREV)
		htbuf->status = AIPU_MEM_HOLD_TYPE_IDLE;
	else
		dev_info(mm->dev, "ABNORMAL UNLINK CUR HOLD TCB STATUS %d\n", htbuf->status);

	dev_dbg(mm->dev, "unlink prev hold index %llu status %d, "
		"unlink curr hold tcb index %llu status %d tail_refs %u",
		prev_index, prev_status, htbuf->index, htbuf->status,
		htbuf->tail_refs);

unlock:
	if (ret) {
		if (!tbuf)
			tbuf = htbuf->prev_tbuf;
		htbuf->prev_tbuf = NULL;
		htbuf->prev_tail_tcb = NULL;
		htbuf->prev_htbuf = NULL;
		htbuf->job_bound = false;
	}
	spin_unlock_irqrestore(&mm->shlock, flags);

	/* Drop htbuf's kref on prev_tbuf (atomic-safe kmem_cache_free when ref hits 0). */
	if (tbuf)
		aipu_tcb_buf_put(tbuf);
	return ret;
}

int aipu_mm_unlink_tcb(struct aipu_memory_manager *mm, u64 curr_hold)
{
	struct aipu_hold_tcb_buf *htbuf;

	if (!mm)
		return -EINVAL;

	htbuf = aipu_mm_get_hold_htbuf(mm, curr_hold);
	if (!htbuf)
		return -EFAULT;

	return aipu_mm_unlink_tcb_htbuf(mm, htbuf);
}

u64 aipu_mm_get_asid_base(struct aipu_memory_manager *mm, u32 asid)
{
	if (!mm || asid >= ZHOUYI_ASID_COUNT)
		return 0;

	if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 && mm->use_v3_custom_iova)
		return mm->asid_iova[asid].asid_base;

	return mm->default_asid_base;
}

u64 aipu_mm_get_asid_size(struct aipu_memory_manager *mm, u32 asid)
{
	if (!mm || asid >= ZHOUYI_ASID_COUNT)
		return 0;

	if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 && mm->use_v3_custom_iova)
		return mm->asid_iova[asid].iova_size;

	return mm->default_asid_size;
}

void aipu_mm_get_asid(struct aipu_memory_manager *mm, struct aipu_cap *cap)
{
	int i;

	if (!mm || !cap)
		return;

	for (i = 0; i < mm->valid_asid_cnt; i++)
		cap->asid_base[i] = aipu_mm_get_asid_base(mm, i);
}

u32 aipu_mm_get_asid_cnt(struct aipu_memory_manager *mm)
{
	if (!mm)
		return 0;
	return mm->valid_asid_cnt;
}

int aipu_mm_init_gm(struct aipu_memory_manager *mm, int bytes)
{
	if (!mm || !bytes || mm->gm_policy == AIPU_GM_POLICY_NONE)
		return -EINVAL;

	mm->gm_bytes = bytes;
	return 0;
}

int aipu_mm_gm_policy_switch(struct aipu_memory_manager *mm, enum aipu_gm_policy next)
{
	int ret = 0;

	if (!mm || mm->version != AIPU_ISA_VERSION_ZHOUYI_V3)
		return -EINVAL;

	if (next == mm->gm_policy)
		return ret;

	mutex_lock(&mm->lock);
	mm->gm_policy = next;
	mutex_unlock(&mm->lock);
	return ret;
}

void aipu_mm_get_gm(struct aipu_memory_manager *mm, struct aipu_cap *cap)
{
	if (!mm || !cap)
		return;

	cap->gm0_size = 0;
	cap->gm1_size = 0;

	mutex_lock(&mm->lock);
	if (mm->gm_policy == AIPU_GM_POLICY_SHARED) {
		cap->gm0_size = mm->gm_bytes;
	} else {
		cap->gm0_size = mm->gm_bytes >> 1;
		cap->gm1_size = cap->gm0_size;
	}
	mutex_unlock(&mm->lock);
}

static inline size_t get_cache_line_size(void)
{
#ifdef CONFIG_ARM64
	unsigned long cache_line_size;
	asm volatile("mrs %0, ctr_el0" : "=r" (cache_line_size));
	cache_line_size = 4 << ((cache_line_size >> 16) & 0xf);
    	return cache_line_size;
#elif defined(CONFIG_ARM)
	return L1_CACHE_BYTES;
#elif defined(CONFIG_X86_64)
	return boot_cpu_data.x86_cache_alignment;
#elif defined(CONFIG_RISCV)
	return L1_CACHE_BYTES;
#else
	return L1_CACHE_BYTES;
#endif
}

// For ARM64 ISA
#ifdef CONFIG_ARM64
static void arm64_cache_barrier(void)
{
	asm volatile("dsb sy" ::: "memory");
}

/* Clean+invalidate a range WITHOUT the trailing barrier. Callers that flush
 * many ranges back-to-back (e.g. per-page loops) should call this and then
 * issue arm64_cache_barrier() exactly once, instead of paying a full-system
 * dsb per range. */
static void arm64_flush_cache_range_nb(void *vaddr, size_t size)
{
	unsigned long start = (unsigned long)vaddr;
	unsigned long end = start + size;
	unsigned long cache_line_size = get_cache_line_size();
	unsigned long addr;

	start &= ~(cache_line_size - 1);
	end = (end + cache_line_size - 1) & ~(cache_line_size - 1);

	for (addr = start; addr < end; addr += cache_line_size) {
		asm volatile("dc civac, %0" : : "r" (addr) : "memory");
	}
}

static void arm64_invalidate_cache_range_nb(void *vaddr, size_t size)
{
	unsigned long start = (unsigned long)vaddr;
	unsigned long end = start + size;
	unsigned long cache_line_size = get_cache_line_size();
	unsigned long addr;

	start &= ~(cache_line_size - 1);
	end = (end + cache_line_size - 1) & ~(cache_line_size - 1);

	for (addr = start; addr < end; addr += cache_line_size) {
		asm volatile("dc ivac, %0" : : "r" (addr) : "memory");
	}
}

static void arm64_flush_cache_range(void *vaddr, size_t size)
{
	arm64_flush_cache_range_nb(vaddr, size);
	arm64_cache_barrier();
}

static void arm64_clean_cache_range(void *vaddr, size_t size)
{
	unsigned long start = (unsigned long)vaddr;
	unsigned long end = start + size;
	unsigned long cache_line_size = get_cache_line_size();
	unsigned long addr;

	start &= ~(cache_line_size - 1);
	end = (end + cache_line_size - 1) & ~(cache_line_size - 1);

	for (addr = start; addr < end; addr += cache_line_size) {
		asm volatile("dc cvac, %0" : : "r" (addr) : "memory");
	}
	asm volatile("dsb sy" ::: "memory");
}

static void arm64_invalidate_cache_range(void *vaddr, size_t size)
{
	unsigned long start = (unsigned long)vaddr;
	unsigned long end = start + size;
	unsigned long cache_line_size = get_cache_line_size();
	unsigned long addr;

	//pr_info("cache_line_size %ld\n", cache_line_size);
	start &= ~(cache_line_size - 1);
	end = (end + cache_line_size - 1) & ~(cache_line_size - 1);

	for (addr = start; addr < end; addr += cache_line_size) {
		asm volatile("dc ivac, %0" : : "r" (addr) : "memory");
	}
	asm volatile("dsb sy" ::: "memory");
}

// For ARM32 ISA
#elif defined(CONFIG_ARM)
static void arm_flush_cache_range(void *vaddr, size_t size)
{
	unsigned long start = (unsigned long)vaddr;
	unsigned long end = start + size;

	__cpuc_flush_dcache_area(vaddr, size);
	outer_flush_range(__pa(start), __pa(end));
}

static void arm_clean_cache_range(void *vaddr, size_t size)
{
	unsigned long start = (unsigned long)vaddr;
	unsigned long end = start + size;

	__cpuc_clean_dcache_area(vaddr, size);
	outer_clean_range(__pa(start), __pa(end));
}

static void arm_invalidate_cache_range(void *vaddr, size_t size)
{
	__cpuc_flush_dcache_area(vaddr, size);
	outer_inv_range(__pa(vaddr), __pa(vaddr) + size);
}

// For x86_64 ISA
#elif defined(CONFIG_X86_64)
static void x86_flush_cache_range(void *vaddr, size_t size)
{
	clflush_cache_range(vaddr, size);
}

static void x86_clean_cache_range(void *vaddr, size_t size)
{
	clflush_cache_range(vaddr, size);
}

static void x86_invalidate_cache_range(void *vaddr, size_t size)
{
	clflush_cache_range(vaddr, size);
}

// For RISC-V ISA
#elif defined(CONFIG_RISCV)
static void riscv_flush_cache_range(void *vaddr, size_t size)
{
	flush_icache_range((unsigned long)vaddr, (unsigned long)vaddr + size);
}

static void riscv_clean_cache_range(void *vaddr, size_t size)
{
	flush_icache_range((unsigned long)vaddr, (unsigned long)vaddr + size);
}

static void riscv_invalidate_cache_range(void *vaddr, size_t size)
{
	flush_icache_range((unsigned long)vaddr, (unsigned long)vaddr + size);
}
#else
	#error "Unsupported architecture."
#endif

/*
 * not __init: this runs from probe, and once the module-global
 * aipu clears on unbind, a re-bind reaches it again after .init.text is gone.
 */
// Initialize cache operation pointer
static int init_cache_ops(struct aipu_memory_manager *mm)
{
	struct __cache_ops *cache_ops = &mm->cache_ops;
	cache_ops->cache_line_size = get_cache_line_size();

#ifdef CONFIG_ARM64
	cache_ops->flush_range = arm64_flush_cache_range;
	cache_ops->clean_range = arm64_clean_cache_range;
	cache_ops->invalidate_range = arm64_invalidate_cache_range;
	cache_ops->flush_range_nb = arm64_flush_cache_range_nb;
	cache_ops->flush_barrier = arm64_cache_barrier;
	aipu_invalidate_range_nb = arm64_invalidate_cache_range_nb;
#elif defined(CONFIG_ARM)
	cache_ops->flush_range = arm_flush_cache_range;
	cache_ops->clean_range = arm_clean_cache_range;
	cache_ops->invalidate_range = arm_invalidate_cache_range;
	cache_ops->flush_range_nb = NULL;
	cache_ops->flush_barrier = NULL;
	aipu_invalidate_range_nb = NULL;
#elif defined(CONFIG_X86_64)
	cache_ops->flush_range = x86_flush_cache_range;
	cache_ops->clean_range = x86_clean_cache_range;
	cache_ops->invalidate_range = x86_invalidate_cache_range;
	cache_ops->flush_range_nb = NULL;
	cache_ops->flush_barrier = NULL;
	aipu_invalidate_range_nb = NULL;
#elif defined(CONFIG_RISCV)
	cache_ops->flush_range = riscv_flush_cache_range;
	cache_ops->clean_range = riscv_clean_cache_range;
	cache_ops->invalidate_range = riscv_invalidate_cache_range;
	cache_ops->flush_range_nb = NULL;
	cache_ops->flush_barrier = NULL;
	aipu_invalidate_range_nb = NULL;
#else
	#error "Unsupported architecture"
#endif

	return 0;
}
//For external api
void aipu_cache_flush(struct aipu_memory_manager *mm, void *vaddr, size_t size)
{
	if (!mm || !vaddr || !size)
		return;

	if(mm->cache_ops.flush_range)
		mm->cache_ops.flush_range(vaddr, size);
	return;
}

void aipu_cache_clean(struct aipu_memory_manager *mm, void *vaddr, size_t size)
{
	if (!mm || !vaddr || !size)
		return;

	if(mm->cache_ops.clean_range)
 		mm->cache_ops.clean_range(vaddr, size);
	return;
}

void aipu_cache_invalidate(struct aipu_memory_manager *mm, void *vaddr, size_t size)
{
	if (!mm || !vaddr || !size)
		return;

	if(mm->cache_ops.invalidate_range)
		mm->cache_ops.invalidate_range(vaddr, size);
	return;
}

/*
 * aipu_get_block_buffer() lived here. It dropped buffer_mutex before walking
 * the buffer's phy_blocks, so both the buffer (kfree'd by
 * aipu_mm_v3_destroy_buffer_now) and the list itself (mutated under
 * phy_mutex by the same function) were unprotected across the walk. Its sole
 * caller was the dma-buf exporter, which now uses aipu_mm_v3_find_block_by
 * _iova -- the correct sibling, which holds buffer_mutex across the search
 * and nests phy_mutex for the inner walk, and returns the same thing.
 */

static struct aipu_iova_buffer *
aipu_mm_v3_get_owned_buffer_by_exec_id(struct aipu_memory_manager *mm, u64 exec_id,
				       struct file *filp, const char *str)
{
	struct aipu_iova_buffer *buffer = NULL;
	struct aipu_iova_buffer *found = NULL;

	if (!mm || !exec_id || !filp) {
		if (mm && mm->dev)
			dev_err(mm->dev, "Invalid parameter to get iova buffer %s.\n", str);
		return NULL;
	}

	mutex_lock(&mm->buffer_mutex);
	list_for_each_entry(buffer, &mm->buffer_list, node) {
		if (buffer->exec_id == exec_id &&
		    buffer->filp == filp &&
		    !buffer->unlinked) {
			if (kref_get_unless_zero(&buffer->kref))
				found = buffer;
			break;
		}
	}
	if (!found)
		dev_err(mm->dev, "tid %d pid %d can't find owned exec_id 0x%llx %s\n",
			task_tgid_nr(current), task_pid_nr(current), exec_id, str);
	mutex_unlock(&mm->buffer_mutex);
	return found;
}

static void aipu_dma_free_pages(struct page **pages, int count)
{
	if (!pages)
		return;

	while (count--)
		__free_page(pages[count]);
	kvfree(pages);
}

static struct page **aipu_dma_alloc_pages(struct device *dev,
		unsigned int count, unsigned long order_mask, gfp_t gfp)
{
	struct page **pages;
	unsigned int i = 0, nid = dev_to_node(dev);

#if KERNEL_VERSION(6, 8, 0) <= LINUX_VERSION_CODE
	order_mask &= (2U << MAX_PAGE_ORDER) - 1;
#else
	order_mask &= (2U << MAX_ORDER) - 1;
#endif
	if (!order_mask)
		return NULL;

	pages = kvzalloc(count * sizeof(*pages), GFP_KERNEL);
	if (!pages)
		return NULL;

	/* IOMMU can map any pages, so himem can also be used here */
	gfp |= __GFP_NOWARN | GFP_KERNEL;

	/* It makes no sense to muck about with huge pages */
	gfp &= ~__GFP_COMP;

	while (count) {
		struct page *page = NULL;
		unsigned int order_size;

		/*
		 * Higher-order allocations are a convenience rather
		 * than a necessity, hence using __GFP_NORETRY until
		 * falling back to minimum-order allocations.
		 */
		for (order_mask &= (2U << __fls(count)) - 1;
		     order_mask; order_mask &= ~order_size) {
			unsigned int order = __fls(order_mask);
			gfp_t alloc_flags = gfp;

			order_size = 1U << order;
			if (order_mask > order_size)
				alloc_flags |= __GFP_NORETRY;

			page = alloc_pages_node(nid, alloc_flags, order);
			if (!page)
				continue;
			if (order)
				split_page(page, order);
			break;
		}
		if (!page) {
			aipu_dma_free_pages(pages, i);
			return NULL;
		}
		count -= order_size;
		while (order_size--)
			pages[i++] = page++;
	}

	return pages;
}

int aipu_alloc_dma_iova_phy_user(struct aipu_memory_manager *mm, struct aipu_buf_request *buf_req,
				 struct aipu_buf_request __user *ureq, struct file *filp)
{
	struct aipu_iova_buffer *buffer = NULL;
	unsigned long flags;
	int ret = 0;

	if (!mm || !buf_req)
		return -EINVAL;

	/* V3 + IOMMU with custom IOVA domain */
	if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 &&
	    mm->has_iommu && mm->use_v3_custom_iova) {
		struct aipu_priv *aipu = container_of(mm, struct aipu_priv, mm);
		struct aipu_phy_block *new_block = NULL;
		struct aipu_tcb_buf *tbuf = NULL;
		u64 block_iova = 0;
		bool newly_allocated = false;
		bool defer_publish = (ureq != NULL);

		dev_dbg(mm->dev, "V3: alloc_dma_iova_phy mode=%d asid=%d bytes=0x%llx type=%d\n",
			buf_req->alloc_mode, buf_req->asid, buf_req->bytes, buf_req->data_type);
		if (!buf_req->bytes || buf_req->asid >= ZHOUYI_ASID_COUNT) {
			dev_err(mm->dev, "V3: invalid alloc request: bytes 0x%llx asid %u\n",
				buf_req->bytes, buf_req->asid);
			return -EINVAL;
		}

		/*
		 * Zhouyi V3 hardware addresses TCB chains using 32-bit offsets
		 * relative to ASID 0; enforce ASID 0 and minimum TCB size before
		 * mutating IOVA/backing state. Pre-allocate TCB tracking metadata
		 * so metadata OOM cannot strand a mapped physical block.
		 */
		if (buf_req->data_type == AIPU_MM_DATA_TYPE_TCB) {
			if (buf_req->asid != AIPU_BUF_ASID_0 ||
			    buf_req->bytes < sizeof(struct aipu_tcb)) {
				dev_err(mm->dev,
					"V3: invalid TCB alloc (asid %u, bytes 0x%llx)\n",
					buf_req->asid, buf_req->bytes);
				return -EINVAL;
			}
			if (mm->v3_tcb_buf_head) {
				tbuf = kmem_cache_zalloc(mm->tbuf_cache, GFP_KERNEL);
				if (!tbuf)
					return -ENOMEM;
				kref_init(&tbuf->kref);
				tbuf->mm = mm;
				tbuf->removed = false;
				INIT_LIST_HEAD(&tbuf->node);
				RB_CLEAR_NODE(&tbuf->rb);
				tbuf->reg = NULL;
			}
		}

		switch (buf_req->alloc_mode) {
		case AIPU_DMA_BUF_MALLOC_DEFAULT:
		case AIPU_DMA_BUF_MALLOC_IOVA_PHY:
			/* Keep buffer unpublished until copy_to_user succeeds. */
			buffer = aipu_mm_v3_alloc_iova_internal(mm, buf_req, filp, !defer_publish);
			if (!buffer) {
				ret = -ENOMEM;
				goto v3_free_tbuf;
			}
			newly_allocated = true;

			ret = aipu_mm_v3_alloc_phy_and_map(mm, buffer, buf_req,
							   &block_iova, &new_block, true);
			if (ret) {
				if (!defer_publish)
					aipu_mm_v3_unlink_and_put_buffer(mm, buffer);
				aipu_mm_v3_buffer_put(buffer);
				goto v3_free_tbuf;
			}

			buf_req->desc.pa = aipu_mm_v3_iova_to_pa(mm, block_iova, buf_req->asid);
			buf_req->desc.dev_offset = buf_req->desc.pa;
			buf_req->desc.exec_id = buf_req->exec_id;
			buf_req->desc.asid = buf_req->asid;
			break;

		case AIPU_DMA_BUF_MALLOC_IOVA:
			buffer = aipu_mm_v3_alloc_iova_internal(mm, buf_req, filp, !defer_publish);
			if (!buffer) {
				ret = -ENOMEM;
				goto v3_free_tbuf;
			}
			newly_allocated = true;
			buf_req->desc.pa = aipu_mm_v3_iova_to_pa(mm, buffer->iova_start, buf_req->asid);
			buf_req->desc.dev_offset = buf_req->desc.pa;
			buf_req->desc.exec_id = buf_req->exec_id;
			buf_req->desc.asid = buf_req->asid;
			break;

		case AIPU_DMA_BUF_MALLOC_PHY:
			/* Require caller-owned buffer matched by exec_id + filp + ASID. */
			buffer = aipu_mm_v3_get_owned_buffer_by_exec_id(mm, buf_req->exec_id, filp,
									"v3 malloc phy");
			if (!buffer) {
				ret = -EINVAL;
				goto v3_free_tbuf;
			}
			if (buf_req->asid != buffer->asid) {
				aipu_mm_v3_buffer_put(buffer);
				ret = -EINVAL;
				goto v3_free_tbuf;
			}
			/*
			 * When ureq != NULL, keep new_block UNPUBLISHED until
			 * copy_to_user succeeds so no concurrent consumer can
			 * observe or vmap it prior to transaction commit.
			 */
			ret = aipu_mm_v3_alloc_phy_and_map(mm, buffer, buf_req,
							   &block_iova, &new_block, !defer_publish);
			if (ret) {
				aipu_mm_v3_buffer_put(buffer);
				goto v3_free_tbuf;
			}
			buf_req->desc.pa = aipu_mm_v3_iova_to_pa(mm, block_iova, buffer->asid);
			buf_req->desc.dev_offset = buf_req->desc.pa;
			buf_req->desc.exec_id = buf_req->exec_id;
			buf_req->desc.asid = buffer->asid;
			break;

		default:
			ret = -EINVAL;
			goto v3_free_tbuf;
		}

		if (ureq && copy_to_user(ureq, buf_req, sizeof(*buf_req))) {
			aipu_dma_res_write_lock(mm);
			if (newly_allocated) {
				/*
				 * Unpublished buffer: destroy immediately when idle,
				 * or defer automatically via aipu_mm_v3_buffer_release()
				 * if another job is active on the shared domain.
				 */
				aipu_mm_v3_buffer_put(buffer);
			} else if (new_block) {
				/* Unpublished MALLOC_PHY block: safe to roll back when idle. */
				if (!armchina_aipu_has_active_jobs(aipu)) {
					aipu_mm_v3_rollback_unpublished_phy_block(mm, buffer,
										  new_block);
				} else {
					/* Retain mapped on parent buffer until safe idle free. */
					mutex_lock(&buffer->phy_mutex);
					buffer->ref_count++;
					list_add_tail(&new_block->list, &buffer->phy_blocks);
					mutex_unlock(&buffer->phy_mutex);
				}
				aipu_mm_v3_buffer_put(buffer);
			} else {
				aipu_mm_v3_buffer_put(buffer);
			}
			aipu_dma_res_write_unlock(mm);
			smp_mb();
			if (!armchina_aipu_has_active_jobs(aipu) &&
			    atomic_read(&mm->deferred_reclaim_pending) > 0)
				armchina_aipu_schedule_deferred_reclaim(aipu);
			ret = -EFAULT;
			goto v3_free_tbuf;
		}

		/* Transaction committed: publish buffer or newly appended block. */
		if (defer_publish) {
			if (newly_allocated) {
				aipu_mm_v3_publish_buffer(mm, buffer);
			} else if (new_block) {
				mutex_lock(&buffer->phy_mutex);
				buffer->ref_count++;
				list_add_tail(&new_block->list, &buffer->phy_blocks);
				mutex_unlock(&buffer->phy_mutex);
			}
		}

		/*
		 * Register or extend TCB descriptor only after commit succeeds and
		 * while the owning buffer is still published, avoiding duplicate
		 * descriptors when two-stage MALLOC_IOVA + MALLOC_PHY allocations
		 * share the same base address.
		 */
		if (tbuf) {
			u64 new_head = buf_req->desc.pa;
			u64 new_tail = buf_req->desc.pa + buf_req->desc.bytes -
				       sizeof(struct aipu_tcb);
			struct aipu_tcb_buf *existing;

			mutex_lock(&mm->buffer_mutex);
			if (!buffer->unlinked) {
				spin_lock_irqsave(&mm->slock, flags);
				existing = aipu_tcb_tree_find_covering_locked(mm, new_head);
				if (existing) {
					if (new_tail > existing->tail)
						existing->tail = new_tail;
				} else {
					tbuf->head = new_head;
					tbuf->tail = new_tail;
					tbuf->tail_tcb = NULL;
					tbuf->dep_job_id = 0;
					tbuf->pinned = false;
					list_add_tail(&tbuf->node, &mm->v3_tcb_buf_head->node);
					aipu_tcb_tree_insert(mm, tbuf);
					tbuf = NULL;
				}
				spin_unlock_irqrestore(&mm->slock, flags);
			}
			mutex_unlock(&mm->buffer_mutex);
			if (tbuf)
				aipu_tcb_buf_put(tbuf);
		}

		/* Drop caller ref acquired from alloc_iova / get_owned_buffer_by_exec_id. */
		aipu_mm_v3_buffer_put(buffer);
		return 0;

v3_free_tbuf:
		if (tbuf)
			aipu_tcb_buf_put(tbuf);
		return ret;
	}

	/*
	 * Non-V3 / no-exclusive-IOMMU-domain path: only standard DMA / reserved
	 * memory allocations are supported; custom IOVA/PHY manipulation requires
	 * an exclusive driver-owned IOMMU domain.
	 */
	if (buf_req->alloc_mode != AIPU_DMA_BUF_MALLOC_DEFAULT)
		return -EOPNOTSUPP;

	return aipu_mm_alloc_internal(mm, buf_req, ureq, filp);
}

int aipu_alloc_dma_iova_phy(struct aipu_memory_manager *mm, struct aipu_buf_request *buf_req,
			    struct file *filp)
{
	return aipu_alloc_dma_iova_phy_user(mm, buf_req, NULL, filp);
}

void aipu_mm_v3_buffer_get(struct aipu_iova_buffer *buffer)
{
	if (buffer)
		kref_get(&buffer->kref);
}

void aipu_mm_v3_buffer_put(struct aipu_iova_buffer *buffer)
{
	if (buffer)
		kref_put(&buffer->kref, aipu_mm_v3_buffer_release);
}

/*
 * Lookup-and-reference helper: acquires a kref under mm->buffer_mutex so a
 * concurrent FREE_BUF cannot dismantle the buffer while the caller uses it.
 */
static struct aipu_iova_buffer *aipu_mm_v3_get_buffer_by_iova(struct aipu_memory_manager *mm,
							      u64 iova, struct file *filp)
{
	struct aipu_iova_buffer *buffer = NULL;

	if (!mm || !mm->use_v3_custom_iova)
		return NULL;

	mutex_lock(&mm->buffer_mutex);
	buffer = aipu_buffer_tree_find(mm, iova);
	if (buffer && !buffer->unlinked && buffer->filp == filp) {
		if (!kref_get_unless_zero(&buffer->kref))
			buffer = NULL;
	} else {
		buffer = NULL;
	}
	mutex_unlock(&mm->buffer_mutex);

	return buffer;
}

static struct aipu_iova_buffer *aipu_mm_v3_get_owned_buffer_by_pa(struct aipu_memory_manager *mm,
								  u64 dev_pa, struct file *filp,
								  u64 *out_iova, u32 *out_asid)
{
	struct aipu_iova_buffer *buffer;
	u64 iova;
	u32 asid;

	if (!mm || !mm->use_v3_custom_iova)
		return NULL;

	for (asid = 0; asid < ZHOUYI_ASID_COUNT; asid++) {
		iova = aipu_mm_v3_pa_to_iova(mm, dev_pa, asid);
		if (!iova)
			continue;
		buffer = aipu_mm_v3_get_buffer_by_iova(mm, iova, filp);
		if (buffer) {
			if (buffer->asid == asid) {
				if (out_iova)
					*out_iova = iova;
				if (out_asid)
					*out_asid = asid;
				return buffer;
			}
			aipu_mm_v3_buffer_put(buffer);
		}
	}

	return NULL;
}

/* Unlink buffer from table under mm->buffer_mutex; returns true if caller now owns table ref. */
static bool aipu_mm_v3_unlink_buffer_locked(struct aipu_memory_manager *mm,
					    struct aipu_iova_buffer *buffer)
{
	if (!buffer || buffer->unlinked)
		return false;

	buffer->unlinked = true;
	list_del_init(&buffer->node);
	aipu_buffer_tree_erase(mm, buffer);
	if (mm->buffer_count)
		mm->buffer_count--;
	return true;
}

static void aipu_mm_v3_unlink_and_put_buffer(struct aipu_memory_manager *mm,
					     struct aipu_iova_buffer *buffer)
{
	bool drop_table_ref = false;

	if (!mm || !buffer)
		return;

	mutex_lock(&mm->buffer_mutex);
	drop_table_ref = aipu_mm_v3_unlink_buffer_locked(mm, buffer);
	mutex_unlock(&mm->buffer_mutex);

	if (drop_table_ref)
		aipu_mm_v3_buffer_put(buffer);
}

/**
 * aipu_mm_v3_pa_owned_by - does an NPU-view PA fall inside a buffer owned by @filp?
 */
bool aipu_mm_v3_pa_owned_by(struct aipu_memory_manager *mm, u64 pa, struct file *filp)
{
	struct aipu_iova_buffer *buffer;

	if (!mm || !filp)
		return false;

	if (!(mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 &&
	      mm->has_iommu && mm->use_v3_custom_iova))
		return true;

	buffer = aipu_mm_v3_get_owned_buffer_by_pa(mm, pa, filp, NULL, NULL);
	if (!buffer)
		return false;

	aipu_mm_v3_buffer_put(buffer);
	return true;
}

/**
 * aipu_mm_v3_get_tcb_buf_locked - Look up and reference a V3 TCB descriptor under mm->slock.
 *
 * Caller MUST hold mm->slock. Returns a kref-counted descriptor or NULL.
 */
static struct aipu_tcb_buf *aipu_mm_v3_get_tcb_buf_locked(struct aipu_memory_manager *mm,
							  u64 pa)
{
	struct rb_node *n = mm->v3_tcb_tree.rb_node;
	struct aipu_tcb_buf *curr, *floor = NULL;

	if (!mm->v3_tcb_buf_head)
		return NULL;

	while (n) {
		curr = rb_entry(n, struct aipu_tcb_buf, rb);
		if (pa < curr->head) {
			n = n->rb_left;
		} else {
			floor = curr;
			n = n->rb_right;
		}
	}
	if (floor && !floor->removed && pa <= floor->tail &&
	    kref_get_unless_zero(&floor->kref))
		return floor;

	return NULL;
}

int aipu_free_dma_iova_phy(struct aipu_memory_manager *mm, struct aipu_buf_desc *desc, struct file *filp)
{
	struct aipu_iova_buffer *buffer = NULL;
	u64 iova;
	u32 asid;

	if (!desc || !mm)
		return -EINVAL;

	/* V3 custom IOVA path */
	if (mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 &&
	    mm->has_iommu && mm->use_v3_custom_iova) {
		/*
		 * Atomically locate and unlink the owned buffer under buffer_mutex
		 * before dropping its table ref outside the lock. If any active job
		 * or concurrent ioctl still holds a kref, destruction waits until
		 * the final reference is released.
		 */
		mutex_lock(&mm->buffer_mutex);
		for (asid = 0; asid < ZHOUYI_ASID_COUNT; asid++) {
			struct aipu_iova_buffer *cand;

			iova = aipu_mm_v3_pa_to_iova(mm, desc->pa, asid);
			if (!iova)
				continue;

			cand = aipu_buffer_tree_find(mm, iova);
			if (cand && !cand->unlinked &&
			    cand->asid == asid && cand->filp == filp) {
				if (aipu_mm_v3_unlink_buffer_locked(mm, cand))
					buffer = cand;
				break;
			}
		}
		mutex_unlock(&mm->buffer_mutex);

		if (!buffer) {
			dev_err(mm->dev, "V3: no owned buffer for PA 0x%llx in any ASID window\n",
				desc->pa);
			return -EINVAL;
		}

		aipu_mm_v3_buffer_put(buffer);
		return 0;
	}

	/* Standard DMA / reserved-memory path */
	if (desc->exec_id)
		return -EINVAL;
	return aipu_mm_free(mm, desc, filp, true);
}

int aipu_rebind_dma_iova_phy(struct aipu_memory_manager *mm, struct aipu_rebind_buf_desc *desc, struct file *filp)
{
	if (!mm || !desc)
		return -EINVAL;

	dev_err_once(mm->dev, "REBIND_DMA_BUF is not supported\n");
	return -EOPNOTSUPP;
}

/* ============================================================================
 * V3 Custom IOVA Domain Support
 *
 * Per-ASID 4GB IOVA slots (3GB usable + top 1GB never-map barrier) for V3:
 * - ASID 0: IOVA [0,    3GB) usable, [3GB,  4GB) never-map -> NPU view: asid_base + offset
 * - ASID 1: IOVA [4GB,  7GB) usable, [7GB,  8GB) never-map -> NPU view: asid_base + offset
 * - ASID 2: IOVA [8GB, 11GB) usable, [11GB,12GB) never-map -> NPU view: asid_base + offset
 * - ASID 3: IOVA [12GB,15GB) usable, [15GB,16GB) never-map -> NPU view: asid_base + offset
 * ============================================================================ */

/**
 * aipu_mm_v3_init_iova_domain - Initialize IOVA domain for V3 per-ASID support
 * @mm: memory manager
 * 
 * Return: 0 on success, error code otherwise
 */
int aipu_mm_v3_init_iova_domain(struct aipu_memory_manager *mm)
{
	struct iommu_domain *domain;
	struct list_head resv_list;
	struct iommu_resv_region *entry;
	u64 aperture_start, aperture_end;
	int asid;
	int ret;
	u64 total_iova_size;

	if (!mm || mm->version != AIPU_ISA_VERSION_ZHOUYI_V3)
		return -EINVAL;

	/*
	 * Per-ASID layout: 4GB slot, of which 3GB is usable (cacheable region)
	 * and the top 1GB is reserved as never-map (non-cacheable/core/cluster).
	 * The 1GB never-map zone also serves as a barrier preventing alloc_iova
	 * (which has no lower-bound parameter) from leaking into adjacent ASIDs.
	 *
	 * ASID 0: IOVA [0,    3GB) usable + [3GB,  4GB) never-map
	 * ASID 1: IOVA [4GB,  7GB) usable + [7GB,  8GB) never-map
	 * ASID 2: IOVA [8GB, 11GB) usable + [11GB,12GB) never-map
	 * ASID 3: IOVA [12GB,15GB) usable + [15GB,16GB) never-map
	 */
	#define V3_ASID_SLOT_SIZE	0x100000000ULL	/* 4GB per ASID slot */
	#define V3_ASID_USABLE_SIZE	0xC0000000ULL	/* 3GB usable per ASID */

	/* Initialize per-ASID IOVA info */
	for (asid = 0; asid < ZHOUYI_ASID_COUNT; asid++) {
		mm->asid_iova[asid].iova_base = (u64)asid * V3_ASID_SLOT_SIZE;
		mm->asid_iova[asid].iova_size = V3_ASID_USABLE_SIZE;
		mm->asid_iova[asid].iova_used = 0;
		/* NPU view base: 0, 4GB, 8GB, 12GB for ASID 0-3 */
		mm->asid_iova[asid].asid_base = (u64)asid * V3_ASID_SLOT_SIZE;

		dev_dbg(mm->dev, "V3 ASID %d: IOVA [0x%llx, 0x%llx), NPU base 0x%llx\n",
			asid, mm->asid_iova[asid].iova_base,
			mm->asid_iova[asid].iova_base + V3_ASID_USABLE_SIZE,
			mm->asid_iova[asid].asid_base);
	}

	/* Total IOVA space: 16GB for 4 ASIDs (4GB slots) */
	mm->iova_base = 0;
	mm->iova_size = (u64)ZHOUYI_ASID_COUNT * V3_ASID_SLOT_SIZE;
	total_iova_size = mm->iova_size;

	/*
	 * Allocate and attach a private, driver-owned unmanaged paging domain
	 * so this driver's custom iova_domain has exclusive ownership of the
	 * attached SMMU page tables with zero interference from the default
	 * DMA-IOMMU allocator, and so domain detachment on teardown guarantees
	 * hardware translation invalidation even after persistent unmap errors.
	 */
#if KERNEL_VERSION(6, 10, 0) <= LINUX_VERSION_CODE
	domain = iommu_paging_domain_alloc(mm->dev);
	if (IS_ERR(domain)) {
		ret = PTR_ERR(domain);
		dev_err(mm->dev, "V3: failed to allocate exclusive IOMMU paging domain (%d)\n",
			ret);
		return ret;
	}
#else
	domain = iommu_domain_alloc(mm->dev->bus);
	if (!domain) {
		dev_err(mm->dev, "V3: failed to allocate exclusive IOMMU domain\n");
		return -ENOMEM;
	}
#endif

	aperture_start = domain->geometry.aperture_start;
	aperture_end = domain->geometry.aperture_end;
	if (aperture_start != 0 || (aperture_end && aperture_end < total_iova_size - 1)) {
		dev_err(mm->dev,
			"V3: exclusive IOMMU aperture [0x%llx, 0x%llx] cannot cover [0, 0x%llx)\n",
			aperture_start, aperture_end, total_iova_size);
		iommu_domain_free(domain);
		return -EINVAL;
	}

	ret = iommu_attach_device(domain, mm->dev);
	if (ret) {
		dev_err(mm->dev, "V3: failed to attach exclusive IOMMU domain (%d)\n", ret);
		iommu_domain_free(domain);
		return ret;
	}

	mm->iommu_domain = domain;
	mm->owns_iommu_domain = true;
	mm->dma_mask = fls64(total_iova_size - 1);

	/* Initialize IOVA domain */
	init_iova_domain(&mm->iova_domain, PAGE_SIZE, 0);

	/*
	 * Reserve page 0 so IOVA 0x0 is never allocated.
	 * PA 0x0 (ASID 0 base + offset 0) would be indistinguishable from the
	 * error sentinel used by aipu_mm_v3_pa_to_iova() and callers.
	 */
	if (!reserve_iova(&mm->iova_domain, 0, 0)) {
		dev_err(mm->dev, "V3: failed to reserve IOVA page 0\n");
		ret = -ENOMEM;
		goto err_put_iovad;
	}

	/* Reserve any platform/IOMMU reserved regions that overlap [0, 16 GiB). */
	INIT_LIST_HEAD(&resv_list);
	iommu_get_resv_regions(mm->dev, &resv_list);
	list_for_each_entry(entry, &resv_list, list) {
		u64 rstart = entry->start;
		u64 rend;

		if (!entry->length || rstart >= total_iova_size)
			continue;
		if (check_add_overflow(rstart, entry->length - 1, &rend))
			rend = total_iova_size - 1;
		else
			rend = min_t(u64, rend, total_iova_size - 1);
		if (!reserve_iova(&mm->iova_domain, rstart >> PAGE_SHIFT, rend >> PAGE_SHIFT)) {
			dev_err(mm->dev,
				"V3: failed to reserve IOMMU resv region [0x%llx, 0x%llx]\n",
				rstart, rend);
			ret = -ENOMEM;
			break;
		}
	}
	iommu_put_resv_regions(mm->dev, &resv_list);
	if (ret)
		goto err_put_iovad;

	/* Reserve "never map" zones at each 3GB boundary to prevent wrap-around */
	/* These are the top 1GB of each 4GB window: [3GB,4GB), [7GB,8GB), etc. */
	ret = aipu_mm_v3_reserve_never_map_zones(mm);
	if (ret) {
		dev_err(mm->dev, "V3: failed to reserve never-map zones (%d)\n", ret);
		goto err_put_iovad;
	}

	/* Initialize buffer management */
	mm->buffer_count = 0;
	init_cache_ops(mm);

	/* Initialize V3 TCB buffer tracking list */
	mm->v3_tcb_buf_head = kmem_cache_zalloc(mm->tbuf_cache, GFP_KERNEL);
	if (!mm->v3_tcb_buf_head) {
		ret = -ENOMEM;
		goto err_put_iovad;
	}
	kref_init(&mm->v3_tcb_buf_head->kref);
	mm->v3_tcb_buf_head->mm = mm;
	INIT_LIST_HEAD(&mm->v3_tcb_buf_head->node);
	RB_CLEAR_NODE(&mm->v3_tcb_buf_head->rb);
	mm->v3_tcb_buf_head->reg = NULL;

	dev_info(mm->dev, "V3 exclusive IOMMU domain attached: total 0x%llx (%d ASIDs x 4GB slots, 3GB usable)\n",
		 total_iova_size, ZHOUYI_ASID_COUNT);

	return 0;

err_put_iovad:
	put_iova_domain(&mm->iova_domain);
	iommu_detach_device(mm->iommu_domain, mm->dev);
	iommu_domain_free(mm->iommu_domain);
	mm->iommu_domain = NULL;
	mm->owns_iommu_domain = false;
	return ret;
}

/**
 * aipu_mm_v3_reserve_never_map_zones - Reserve zones that should never be mapped
 * @mm: memory manager
 *
 * Each ASID has a 4GB IOVA slot.  The top 1GB [3GB, 4GB) of each slot
 * corresponds to the NPU's non-cacheable / core / cluster address range
 * and must never be used for DMA.  Reserving it also acts as a barrier
 * that prevents alloc_iova (top-down, no lower-bound) from leaking into
 * the adjacent ASID's usable range.
 */
static int aipu_mm_v3_reserve_never_map_zones(struct aipu_memory_manager *mm)
{
	struct iova_domain *iovad = &mm->iova_domain;
	struct iova *iova;
	u64 never_map_start, never_map_end;
	int asid;
	int ret = 0;

	for (asid = 0; asid < ZHOUYI_ASID_COUNT; asid++) {
		/* Top 1GB of each 4GB slot: [asid*4GB + 3GB, asid*4GB + 4GB) */
		never_map_start = (u64)asid * V3_ASID_SLOT_SIZE + V3_ASID_USABLE_SIZE;
		never_map_end   = (u64)(asid + 1) * V3_ASID_SLOT_SIZE;

		iova = reserve_iova(iovad,
				    never_map_start >> PAGE_SHIFT,
				    (never_map_end - 1) >> PAGE_SHIFT);
		if (!iova) {
			dev_warn(mm->dev, "V3: failed to reserve never-map zone at 0x%llx\n",
				 never_map_start);
			ret = -ENOMEM;
		} else {
			dev_dbg(mm->dev, "V3: ASID %d never-map [0x%llx, 0x%llx)\n",
				asid, never_map_start, never_map_end);
		}
	}

	return ret;
}

static void aipu_mm_unmap_buffer_blocks(struct iommu_domain *domain,
					struct aipu_iova_buffer *buffer)
{
	struct aipu_phy_block *block;

	if (!domain || !buffer)
		return;

	mutex_lock(&buffer->phy_mutex);
	list_for_each_entry(block, &buffer->phy_blocks, list) {
		if (block->iova_start && block->mapped_size) {
			iommu_unmap(domain, block->iova_start, block->mapped_size);
			block->mapped_size = 0;
		}
	}
	mutex_unlock(&buffer->phy_mutex);
}

void aipu_mm_isolate_dma(struct aipu_memory_manager *mm)
{
	if (!mm)
		return;

	if (mm->owns_iommu_domain && mm->iommu_domain) {
		/*
		 * When hardware failed mandatory soft-reset, explicitly clear
		 * every tracked translation in our private paging domain before
		 * detaching (backing pages stay pinned via hw_dma_unquiesced so
		 * no page is freed back to the allocator regardless of host
		 * default-domain behavior after detachment).
		 */
		if (READ_ONCE(mm->hw_dma_unquiesced)) {
			struct aipu_iova_buffer *buf;
			struct aipu_slot *sl;
			LIST_HEAD(def_bufs);
			unsigned long flags;

			mutex_lock(&mm->buffer_mutex);
			list_for_each_entry(buf, &mm->buffer_list, node)
				aipu_mm_unmap_buffer_blocks(mm->iommu_domain, buf);
			list_for_each_entry(buf, &mm->quarantined_buffers, node)
				aipu_mm_unmap_buffer_blocks(mm->iommu_domain, buf);
			mutex_unlock(&mm->buffer_mutex);

			spin_lock_irqsave(&mm->deferred_reclaim_lock, flags);
			list_splice_init(&mm->deferred_buffers, &def_bufs);
			spin_unlock_irqrestore(&mm->deferred_reclaim_lock, flags);

			list_for_each_entry(buf, &def_bufs, node)
				aipu_mm_unmap_buffer_blocks(mm->iommu_domain, buf);

			spin_lock_irqsave(&mm->deferred_reclaim_lock, flags);
			list_splice_tail(&def_bufs, &mm->deferred_buffers);
			spin_unlock_irqrestore(&mm->deferred_reclaim_lock, flags);

			if (mm->slots.next) {
				mutex_lock(&mm->wslot_lock);
				list_for_each_entry(sl, &mm->slots, node) {
					if (sl->mapped) {
						iommu_unmap(mm->iommu_domain, sl->iova_start,
							    sl->mapped);
						sl->mapped = 0;
					}
				}
				mutex_unlock(&mm->wslot_lock);
			}
		}

		iommu_detach_device(mm->iommu_domain, mm->dev);
		iommu_domain_free(mm->iommu_domain);
		mm->iommu_domain = NULL;
		mm->owns_iommu_domain = false;
		mm->dma_isolated = true;
	}
}

static void aipu_mm_v3_buffer_destroy_internal(struct aipu_iova_buffer *buffer);

void aipu_mm_drain_deferred_buffers(struct aipu_memory_manager *mm, bool force)
{
	struct aipu_iova_buffer *buf, *tmp;
	struct aipu_mem_region *reg, *rtmp;
	LIST_HEAD(local_bufs);
	LIST_HEAD(local_regs);
	unsigned long flags;
	int drained = 0;

	if (!mm)
		return;

	spin_lock_irqsave(&mm->deferred_reclaim_lock, flags);
	list_splice_init(&mm->deferred_buffers, &local_bufs);
	list_splice_init(&mm->deferred_regions, &local_regs);
	spin_unlock_irqrestore(&mm->deferred_reclaim_lock, flags);

	list_for_each_entry_safe(buf, tmp, &local_bufs, node) {
		list_del_init(&buf->node);
		aipu_mm_v3_buffer_destroy_internal(buf);
		drained++;
	}
	list_for_each_entry_safe(reg, rtmp, &local_regs, deferred_node) {
		list_del_init(&reg->deferred_node);
		aipu_mm_destroy_region(mm, reg);
		drained++;
	}
	if (drained)
		atomic_sub(drained, &mm->deferred_reclaim_pending);
	(void)force;
}

/**
 * aipu_mm_v3_deinit_iova_domain - Cleanup V3 IOVA domain
 * @mm: memory manager
 */
void aipu_mm_v3_deinit_iova_domain(struct aipu_memory_manager *mm)
{
	struct aipu_tcb_buf *tbuf, *tmp;
	unsigned long flags;

	if (!mm || !mm->use_v3_custom_iova)
		return;

	aipu_mm_drain_deferred_buffers(mm, true);

	/* First pass: attempt normal unmap and cleanup while domain is still attached. */
	if (!mm->dma_isolated) {
		aipu_wslot_cleanup_all(mm, false);
		aipu_mm_v3_cleanup_quarantine(mm, false);
		/*
		 * Detach and destroy our exclusive IOMMU domain BEFORE releasing
		 * remaining quarantined backing pages or tearing down iova_domain.
		 * Detaching reprograms the SMMU STE away from this domain and
		 * flushes IOTLBs; freeing tears down all private page tables.
		 */
		aipu_mm_isolate_dma(mm);
	}

	/* Second pass after domain detachment: release all remaining quarantined backing. */
	if (mm->dma_isolated) {
		aipu_wslot_cleanup_all(mm, true);
		aipu_mm_v3_cleanup_quarantine(mm, true);
	}

	/* Free V3 TCB buffer list */
	if (mm->v3_tcb_buf_head) {
		spin_lock_irqsave(&mm->slock, flags);
		list_for_each_entry_safe(tbuf, tmp, &mm->v3_tcb_buf_head->node, node)
			aipu_tcb_buf_remove_no_lock(mm, tbuf);
		mm->v3_tcb_tree = RB_ROOT;
		spin_unlock_irqrestore(&mm->slock, flags);
		aipu_tcb_buf_put(mm->v3_tcb_buf_head);
		mm->v3_tcb_buf_head = NULL;
	}

	put_iova_domain(&mm->iova_domain);
	mm->use_v3_custom_iova = false;
}

/*
 * aipu_mm_v3_dump_asid_state - dump per-ASID accounting summary.
 *
 * Diagnostic only, called when the IOVA-counter check rejects an
 * allocation. Walks mm->buffer_list and compares the live in-list
 * buffers belonging to @asid (count + summed iova_size) against
 * asid_iova[asid].iova_used and mm->buffer_count. If counter > sum,
 * the leak is on the counter side (a free path decremented the list
 * but not the counter, or never ran at all). If counter ~= sum, the
 * buffers are genuinely still on the list because some fd never
 * closed (or its release path skipped cleanup).
 *
 * Tgid breakdown (up to 16 distinct PIDs) is printed so it is obvious
 * which user-space process owns the surviving buffers.
 */
static void __maybe_unused
aipu_mm_v3_dump_asid_state(struct aipu_memory_manager *mm, u32 asid)
{
	struct aipu_iova_buffer *buffer;
	struct { int tgid; int count; u64 total; } tg[16];
	int n_tg = 0, i;
	int list_total = 0, asid_count = 0;
	u64 asid_total = 0;

	if (!mm || !mm->use_v3_custom_iova || asid >= ZHOUYI_ASID_COUNT)
		return;

	memset(tg, 0, sizeof(tg));

	mutex_lock(&mm->buffer_mutex);
	list_for_each_entry(buffer, &mm->buffer_list, node) {
		list_total++;
		if (buffer->asid != asid)
			continue;
		asid_count++;
		asid_total += buffer->iova_size;

		for (i = 0; i < n_tg; i++)
			if (tg[i].tgid == buffer->tgid)
				break;
		if (i == n_tg && n_tg < (int)ARRAY_SIZE(tg)) {
			tg[n_tg].tgid = buffer->tgid;
			n_tg++;
		}
		if (i < (int)ARRAY_SIZE(tg)) {
			tg[i].count++;
			tg[i].total += buffer->iova_size;
		}
	}
	mutex_unlock(&mm->buffer_mutex);

	dev_info(mm->dev,
		 "V3 ASID %u accounting dump: counter=0x%llx, list=%d buffers on this ASID totalling 0x%llx (mm->buffer_count=%d, list_walk=%d)\n",
		 asid, mm->asid_iova[asid].iova_used,
		 asid_count, asid_total, mm->buffer_count, list_total);

	for (i = 0; i < n_tg; i++)
		dev_info(mm->dev,
			 "  tgid=%d: %d buffers, total 0x%llx\n",
			 tg[i].tgid, tg[i].count, tg[i].total);
}

/**
 * aipu_mm_v3_alloc_iova - Allocate IOVA in specific ASID range
 * @mm: memory manager
 * @buf_req: buffer request (asid, bytes, align_in_page)
 * @filp: file pointer
 * 
 * Return: allocated buffer or NULL on failure
 */
/*
 * aipu_mm_v3_iova_search_from_top - start the next alloc_iova() at the domain's top
 *
 * alloc_iova() searches downward from the domain's cached last 64-bit insertion,
 * which is device-wide. After anything was placed in ASID 1 that node sits inside
 * ASID 1, so a later request for ASID 2 or 3 is placed below it -- in ASID 1's
 * range -- and refused by the range check ("IOVA ... outside ASID n range"), and
 * the higher ASIDs stay unusable until the driver is reloaded. Resetting the
 * cache to the anchor (what the allocator itself does when the cached node is
 * freed) makes the search start at the top; the never-map zones bound each ASID
 * slot from below, so the request lands in its own slot. ASID 0's limit is under
 * 4 GiB and takes the 32-bit cache, which this leaves alone.
 */
static void aipu_mm_v3_iova_search_from_top(struct iova_domain *iovad, u32 asid)
{
	unsigned long flags;

	if (!asid)
		return;
	spin_lock_irqsave(&iovad->iova_rbtree_lock, flags);
	iovad->cached_node = &iovad->anchor.node;
	spin_unlock_irqrestore(&iovad->iova_rbtree_lock, flags);
}

static void aipu_mm_v3_publish_buffer(struct aipu_memory_manager *mm,
				      struct aipu_iova_buffer *buffer)
{
	mutex_lock(&mm->buffer_mutex);
	buffer->unlinked = false;
	kref_get(&buffer->kref); /* table membership ref */
	list_add_tail(&buffer->node, &mm->buffer_list);
	aipu_buffer_tree_insert(mm, buffer);
	mm->buffer_count++;
	mutex_unlock(&mm->buffer_mutex);
}

static struct aipu_iova_buffer *aipu_mm_v3_alloc_iova_internal(struct aipu_memory_manager *mm,
							       struct aipu_buf_request *buf_req,
							       struct file *filp, bool publish)
{
	struct iova_domain *iovad = &mm->iova_domain;
	struct aipu_iova_buffer *buffer = NULL;
	struct aipu_asid_iova_info *asid_info;
	struct iova *iova;
	u64 asid_iova_base, asid_iova_size;
	u64 iova_size;
	unsigned long pfn_lo, pfn_hi;
	u32 asid = buf_req->asid;

	if (asid >= ZHOUYI_ASID_COUNT) {
		dev_err(mm->dev, "V3: invalid ASID %d\n", asid);
		return NULL;
	}

	asid_info = &mm->asid_iova[asid];
	asid_iova_base = asid_info->iova_base;
	asid_iova_size = asid_info->iova_size;

	if (buf_req->bytes > U64_MAX - (PAGE_SIZE - 1))
		return NULL;
	iova_size = ALIGN(buf_req->bytes, PAGE_SIZE);
	spin_lock(&mm->asid_lock);
	{
		u64 new_used;

		if (check_add_overflow(asid_info->iova_used, iova_size, &new_used) ||
		    new_used > asid_iova_size) {
			spin_unlock(&mm->asid_lock);
			dev_err(mm->dev, "V3: ASID %d out of IOVA space (used 0x%llx, need 0x%llx)\n",
				asid, asid_info->iova_used, iova_size);
			return NULL;
		}
		asid_info->iova_used = new_used;
	}
	spin_unlock(&mm->asid_lock);

	buffer = kzalloc(sizeof(*buffer), GFP_KERNEL);
	if (!buffer)
		goto err_unreserve;

	pfn_lo = asid_iova_base >> PAGE_SHIFT;
	pfn_hi = ((asid_iova_base + asid_iova_size) >> PAGE_SHIFT) - 1;

	dev_dbg(mm->dev, "V3: alloc_iova ASID %d, pfn_lo=0x%lx, pfn_hi=0x%lx, size=0x%llx\n",
		asid, pfn_lo, pfn_hi, (u64)(iova_size >> PAGE_SHIFT));

	aipu_mm_v3_iova_search_from_top(iovad, asid);
	iova = alloc_iova(iovad, iova_size >> PAGE_SHIFT, pfn_hi, false);
	if (!iova) {
		dev_err(mm->dev, "V3: alloc_iova failed for ASID %d, size 0x%llx\n",
			asid, iova_size);
		goto err_free_buffer;
	}

	if (iova->pfn_lo < pfn_lo || iova->pfn_hi > pfn_hi) {
		dev_err(mm->dev, "V3: IOVA 0x%lx-0x%lx outside ASID %d range [0x%lx, 0x%lx]\n",
			iova->pfn_lo, iova->pfn_hi, asid, pfn_lo, pfn_hi);
		__free_iova(iovad, iova);
		goto err_free_buffer;
	}

	/* Initialize with caller kref=1; aipu_mm_v3_publish_buffer adds the table ref. */
	kref_init(&buffer->kref);
	buffer->mm = mm;
	buffer->unlinked = true;
	buffer->quarantined = false;
	buffer->iova_start = (u64)iova->pfn_lo << PAGE_SHIFT;
	buffer->iova_size = iova_size;
	buffer->allocated_size = 0;
	buffer->region = buf_req->region;
	buffer->asid = asid;
	buffer->data_type = buf_req->data_type;
	buffer->ref_count = 1;
	WARN_ONCE(!filp && buf_req->data_type != AIPU_MM_DATA_TYPE_TCB &&
		  buf_req->data_type != AIPU_MM_DATA_TYPE_KMD_DMA_BUF,
		"aipu_mm: V3 IOVA alloc filp==NULL with unclaimed data_type=%d "
		"asid=%d size=0x%llx — caller will leak iova_used until module deinit\n",
		buf_req->data_type, asid, iova_size);
	buffer->filp = filp;
	buffer->tgid = task_tgid_nr(current);
	buffer->pid = task_pid_nr(current);
	buffer->exec_id = buf_req->exec_id;
	INIT_LIST_HEAD(&buffer->node);
	INIT_LIST_HEAD(&buffer->phy_blocks);
	RB_CLEAR_NODE(&buffer->rb);
	mutex_init(&buffer->phy_mutex);

	buf_req->desc.pa = buffer->iova_start;
	buf_req->desc.dev_offset = buffer->iova_start;
	buf_req->desc.bytes = iova_size;
	buf_req->desc.asid = asid;
	buf_req->desc.region = AIPU_BUF_REGION_DEFAULT;

	if (publish)
		aipu_mm_v3_publish_buffer(mm, buffer);

	dev_dbg(mm->dev, "V3: allocated IOVA 0x%llx size 0x%llx for ASID %d\n",
		buffer->iova_start, iova_size, asid);

	return buffer;

err_free_buffer:
	kfree(buffer);
err_unreserve:
	spin_lock(&mm->asid_lock);
	if (asid_info->iova_used >= iova_size)
		asid_info->iova_used -= iova_size;
	else
		asid_info->iova_used = 0;
	spin_unlock(&mm->asid_lock);
	return NULL;
}

struct aipu_iova_buffer *aipu_mm_v3_alloc_iova(struct aipu_memory_manager *mm,
					       struct aipu_buf_request *buf_req,
					       struct file *filp)
{
	return aipu_mm_v3_alloc_iova_internal(mm, buf_req, filp, true);
}

/**
 * aipu_mm_v3_flush_block_pages_nb - clean+invalidate every page of a block
 * @mm: memory manager
 * @block: physical block whose backing pages are flushed
 *
 * Flushes on the cacheable linear alias (page_address) WITHOUT issuing a
 * completion barrier. The caller MUST issue exactly one barrier
 * (cache_ops.flush_barrier() or dsb(sy)) after the last block it flushes. This
 * replaces the old per-page flush_range(), which emitted a full-system dsb
 * per 4KB page -- thousands of barriers when flushing a large working set.
 *
 * Falls back to the barrier-carrying flush_range on arches that did not opt
 * in to flush_range_nb (behaviour then matches the original code).
 */
static void aipu_mm_v3_flush_block_pages_nb(struct aipu_memory_manager *mm,
					    struct aipu_phy_block *block)
{
	aipu_mm_v3_block_pages_cmo_nb(mm, block, 0, block->size, false);
}

static bool aipu_mm_v3_range_is_mapped(struct iommu_domain *domain, u64 start, u64 size,
				       u64 *conflict_iova, phys_addr_t *conflict_pa)
{
	u64 off;

	if (!domain || !size)
		return false;

	for (off = 0; off < size; off += PAGE_SIZE) {
		phys_addr_t pa = iommu_iova_to_phys(domain, start + off);

		if (unlikely(pa)) {
			if (conflict_iova)
				*conflict_iova = start + off;
			if (conflict_pa)
				*conflict_pa = pa;
			return true;
		}
		if (((off >> PAGE_SHIFT) & 0x3ff) == 0x3ff)
			cond_resched();
	}
	return false;
}

static bool aipu_mm_v3_retry_unmap_range(struct iommu_domain *domain, u64 start, u64 size)
{
	u64 off = 0;

	if (!domain || !size)
		return true;

	while (off < size) {
		size_t un;

		if (!iommu_iova_to_phys(domain, start + off)) {
			off += PAGE_SIZE;
			continue;
		}
		un = iommu_unmap(domain, start + off, size - off);
		if (!un)
			return false;
		off += un;
	}
	return !aipu_mm_v3_range_is_mapped(domain, start, size, NULL, NULL);
}

/*
 * Verify that an owned IOVA range contains zero residual translations after a
 * failed iommu_map_sg() / iommu_map() call (since Linux 6.19's iommu_map_sg()
 * discards its internal rollback unmap count), attempting explicit unmap for
 * any lingering PTEs. Returns true iff the range is proven translation-free.
 */
static bool aipu_mm_v3_clear_failed_map(struct iommu_domain *domain, u64 start, u64 size)
{
	if (!domain || !size)
		return true;
	if (!aipu_mm_v3_range_is_mapped(domain, start, size, NULL, NULL))
		return true;
	return aipu_mm_v3_retry_unmap_range(domain, start, size);
}

/**
 * aipu_mm_v3_alloc_phy_and_map - Allocate physical pages and map to IOVA
 * @mm: memory manager
 * @buffer: referenced IOVA buffer
 * @buf_req: buffer request for size info
 * @out_iova: optional output receiving the mapped IOVA base of this block
 * @out_block: optional output receiving the newly mapped block
 * @publish: if true, append the block to buffer->phy_blocks immediately
 *
 * Return: 0 on success, negative error code otherwise
 */
int aipu_mm_v3_alloc_phy_and_map(struct aipu_memory_manager *mm,
				 struct aipu_iova_buffer *buffer,
				 struct aipu_buf_request *buf_req,
				 u64 *out_iova,
				 struct aipu_phy_block **out_block,
				 bool publish)
{
	struct aipu_phy_block *block;
	u64 alloc_bytes, pages_64, new_alloc, iova_addr = 0, conflict_iova = 0;
	phys_addr_t conflict_pa = 0;
	u32 page_count;
	ssize_t mapped;
	int ret;

	if (out_block)
		*out_block = NULL;

	if (!mm || !buffer || !buf_req || !mm->iommu_domain)
		return -EINVAL;

	/* Checked 64-bit rounding and conversion before narrowing to u32 page_count. */
	if (!buf_req->bytes || buf_req->bytes > U64_MAX - (PAGE_SIZE - 1))
		return -EINVAL;
	alloc_bytes = ALIGN(buf_req->bytes, PAGE_SIZE);
	pages_64 = alloc_bytes >> PAGE_SHIFT;
	if (!pages_64 || pages_64 > U32_MAX)
		return -EINVAL;
	page_count = (u32)pages_64;

	/* Quick pre-check before page allocation (re-verified under phy_mutex). */
	mutex_lock(&buffer->phy_mutex);
	if (check_add_overflow(buffer->allocated_size, alloc_bytes, &new_alloc) ||
	    new_alloc > buffer->iova_size) {
		u64 cur_alloc = buffer->allocated_size;

		mutex_unlock(&buffer->phy_mutex);
		dev_err(mm->dev, "V3: IOVA buffer full (allocated 0x%llx, need 0x%llx)\n",
			cur_alloc, alloc_bytes);
		return -ENOMEM;
	}
	mutex_unlock(&buffer->phy_mutex);

	/* Allocate physical pages */
	block = kzalloc(sizeof(*block), GFP_KERNEL);
	if (!block)
		return -ENOMEM;

	block->pages = aipu_dma_alloc_pages(mm->dev, page_count,
					    PAGE_SIZE >> PAGE_SHIFT,
					    GFP_KERNEL | __GFP_ZERO);
	if (!block->pages) {
		dev_err(mm->dev, "V3: failed to allocate %u physical pages\n", page_count);
		ret = -ENOMEM;
		goto err_free_block;
	}

	block->size = alloc_bytes;
	block->mapped_size = 0;
	block->page_count = page_count;
	block->dmabuf = NULL;
	block->bind_memory = false;
	INIT_LIST_HEAD(&block->list);

	/* Build scatter-gather table */
	ret = sg_alloc_table_from_pages(&block->sgt, block->pages,
					block->page_count, 0, block->size,
					GFP_KERNEL);
	if (ret) {
		dev_err(mm->dev, "V3: failed to allocate SG table (%d)\n", ret);
		goto err_free_pages;
	}

	/* Serialize sub-block placement and IOMMU mapping under buffer->phy_mutex. */
	mutex_lock(&buffer->phy_mutex);
	if (check_add_overflow(buffer->allocated_size, alloc_bytes, &new_alloc) ||
	    new_alloc > buffer->iova_size) {
		mutex_unlock(&buffer->phy_mutex);
		ret = -ENOMEM;
		goto err_free_sg;
	}
	iova_addr = buffer->iova_start + buffer->allocated_size;

	/* Verify entire [iova_addr, iova_addr + alloc_bytes) range is unoccupied. */
	if (unlikely(aipu_mm_v3_range_is_mapped(mm->iommu_domain, iova_addr, alloc_bytes,
						&conflict_iova, &conflict_pa))) {
		mutex_unlock(&buffer->phy_mutex);
		dev_err(mm->dev,
			"V3: IOVA ownership conflict at 0x%llx (range 0x%llx+0x%llx, ASID %u, existing pa %pa)\n",
			conflict_iova, iova_addr, alloc_bytes, buffer->asid, &conflict_pa);
		ret = -EBUSY;
		goto err_free_sg;
	}

	mapped = iommu_map_sg(mm->iommu_domain, iova_addr, block->sgt.sgl,
			      block->sgt.nents, IOMMU_READ | IOMMU_WRITE,
			      GFP_KERNEL);
	if (mapped < 0 || (u64)mapped != alloc_bytes) {
		int map_err = (mapped < 0) ? (int)mapped : -EIO;

		dev_err(mm->dev,
			"V3: IOMMU map failed/short at IOVA 0x%llx (mapped=%zd, expected 0x%llx)\n",
			iova_addr, mapped, alloc_bytes);
		if (mapped > 0)
			iommu_unmap(mm->iommu_domain, iova_addr, (size_t)mapped);

		/*
		 * Verify zero residual translations across the full attempted
		 * range (even on negative iommu_map_sg returns, whose internal
		 * rollback ignores short unmaps). Quarantine if any remain.
		 */
		if (!aipu_mm_v3_clear_failed_map(mm->iommu_domain, iova_addr, alloc_bytes)) {
			dev_err(mm->dev,
				"V3: residual translations survived failed map at IOVA 0x%llx+0x%llx; quarantining block\n",
				iova_addr, alloc_bytes);
			block->iova_start = iova_addr;
			block->dma_addr = iova_addr;
			block->size = alloc_bytes;
			block->mapped_size = alloc_bytes;
			buffer->ref_count++;
			buffer->allocated_size = new_alloc;
			list_add_tail(&block->list, &buffer->phy_blocks);
			mutex_unlock(&buffer->phy_mutex);
			return -EIO;
		}
		mutex_unlock(&buffer->phy_mutex);
		ret = map_err;
		goto err_free_sg;
	}

	block->iova_start = iova_addr;
	block->dma_addr = iova_addr;
	block->mapped_size = alloc_bytes;
	buffer->allocated_size = new_alloc;
	if (publish) {
		buffer->ref_count++;
		list_add_tail(&block->list, &buffer->phy_blocks);
	}
	mutex_unlock(&buffer->phy_mutex);

	if (out_iova)
		*out_iova = iova_addr;
	if (out_block)
		*out_block = block;
	buf_req->desc.bytes = alloc_bytes;

	/* Flush (clean+invalidate) linear-map cache lines for the freshly zeroed pages. */
	aipu_mm_v3_flush_block_pages_nb(mm, block);
	if (mm->cache_ops.flush_barrier)
		mm->cache_ops.flush_barrier();

	dev_dbg(mm->dev, "V3: mapped IOVA 0x%llx to %u phys pages\n",
		iova_addr, page_count);

	return 0;

err_free_sg:
	sg_free_table(&block->sgt);
err_free_pages:
	aipu_dma_free_pages(block->pages, block->page_count);
err_free_block:
	kfree(block);
	return ret;
}

/*
 * Roll back an UNPUBLISHED MALLOC_PHY block when copy_to_user fails (caller
 * holds down_write(&mm->dma_res_sem) and confirmed no active NPU jobs exist).
 * Because @block was never added to buffer->phy_blocks, no other caller can
 * hold a KVA or reference to it.
 */
static void aipu_mm_v3_rollback_unpublished_phy_block(struct aipu_memory_manager *mm,
						      struct aipu_iova_buffer *buffer,
						      struct aipu_phy_block *block)
{
	if (!mm || !buffer || !block)
		return;

	mutex_lock(&buffer->phy_mutex);
	if (block->iova_start && block->mapped_size && mm->iommu_domain) {
		size_t un = iommu_unmap(mm->iommu_domain, block->iova_start, block->mapped_size);

		if (un != block->mapped_size &&
		    !aipu_mm_v3_clear_failed_map(mm->iommu_domain,
						 block->iova_start, block->mapped_size)) {
			dev_err(mm->dev,
				"V3: short rollback unmap 0x%zx of 0x%llx at IOVA 0x%llx; quarantining block on parent buffer\n",
				un, block->mapped_size, block->iova_start);
			buffer->ref_count++;
			list_add_tail(&block->list, &buffer->phy_blocks);
			mutex_unlock(&buffer->phy_mutex);
			return;
		}
		block->mapped_size = 0;
	}

	if (block->iova_start + block->size ==
	    buffer->iova_start + buffer->allocated_size &&
	    buffer->allocated_size >= block->size)
		buffer->allocated_size -= block->size;
	mutex_unlock(&buffer->phy_mutex);

	if (block->va) {
		vunmap(block->va);
		block->va = NULL;
	}
	if (block->sgt.nents)
		sg_free_table(&block->sgt);
	if (block->pages && !block->bind_memory)
		aipu_dma_free_pages(block->pages, block->page_count);
	kfree(block);
}

/**
 * aipu_mm_v3_block_kva - the block's kernel alias, created if it has none yet
 * @mm:    memory manager
 * @block: the block to alias
 *
 * Replaces the buf_req->data_type gate that used to decide this at allocation
 * time. Nothing a
 * caller wrote in its allocation request takes part; the block is aliased if
 * and only if the kernel dereferences it.
 *
 * Context: MAY SLEEP -- vmap does. Callers must hold buffer->phy_mutex for the
 * buffer owning @block, which is what keeps the block alive across the mapping
 * and serializes two first-touchers; aipu_mm_v3_kva_by_pa() is the only caller
 * and holds it.
 *
 * Concurrency with the plain readers of block->va elsewhere in this file (the
 * cache ioctls, the teardown paths): block->va transitions NULL -> address
 * exactly once in a block's life and never back, and the store below is a
 * release, so an unlocked reader either sees NULL or sees a fully established
 * mapping. A doubled load cannot see two different non-NULL values, which is
 * why `if (block->va) ... block->va` stays correct where it already stood.
 *
 * Failure is reported as NULL -- the same word the callers already handle, all
 * of which turn it into -EFAULT -- rather than as the -ENOMEM the allocation
 * gate raised. An earlier hazard survives the move -- a hold-TCB block
 * reaching aipu_mm_link_tcb with a NULL kva and being dereferenced under
 * mm->shlock. That is still impossible, and now by two independent guards --
 * aipu_mm_hold_tcb_buf_alloc fails the allocation outright if aipu_mm_get_tcb
 * returns NULL, so htbuf->hold_tcb is never set from a failed mapping, and
 * aipu_mm_link_tcb NULL-checks htbuf->hold_tcb under the lock before touching
 * it.
 *
 * Return: the block's kernel virtual address, or NULL if it cannot be mapped.
 */
static void *aipu_mm_v3_block_kva(struct aipu_memory_manager *mm,
				  struct aipu_phy_block *block)
{
	void *va;

	if (!mm || !block || !block->pages || !block->page_count)
		return NULL;

	if (block->va)
		return block->va;

	/*
	 * Map backing RAM as Normal Non-Cacheable (pgprot_writecombine -> MT_NORMAL_NC
	 * on ARM64, matching userspace pgprot_dmacoherent), never Device-nGnRnE.
	 */
	va = vmap(block->pages, block->page_count, VM_MAP,
		  pgprot_writecombine(PAGE_KERNEL));
	if (!va) {
		dev_err(mm->dev, "V3: vmap failed for IOVA 0x%llx size 0x%llx\n",
			block->iova_start, block->size);
		return NULL;
	}

	smp_store_release(&block->va, va);
	return va;
}

/**
 * aipu_mm_v3_validate_and_pin_range - Validate alignment, ownership, type, and full
 *                                     backing extent of [dev_pa, dev_pa + len) and
 *                                     pin the owning V3 IOVA buffer or legacy region.
 *
 * Callers MUST pass exact owner @filp (no cross-owner lookups). When @out_buf
 * or @out_reg receives a non-NULL reference, the caller MUST release it via
 * aipu_mm_v3_buffer_put() / aipu_mm_region_put().
 */
int aipu_mm_v3_validate_and_pin_range(struct aipu_memory_manager *mm, u64 dev_pa, u64 len,
				      u64 align, struct file *filp,
				      bool require_tcb_type, bool map_kva,
				      struct aipu_iova_buffer **out_buf,
				      struct aipu_mem_region **out_reg,
				      void **out_kva, u64 *out_avail)
{
	struct aipu_iova_buffer *buffer;
	struct aipu_phy_block *block;
	u64 dev_end, iova, iova_end;
	u32 asid;

	if (out_buf)
		*out_buf = NULL;
	if (out_reg)
		*out_reg = NULL;
	if (out_kva)
		*out_kva = NULL;
	if (out_avail)
		*out_avail = 0;

	if (!mm || !len)
		return -EINVAL;
	if (align && (!is_power_of_2(align) || !IS_ALIGNED(dev_pa, align)))
		return -EINVAL;
	if (check_add_overflow(dev_pa, len, &dev_end))
		return -EINVAL;

	if (!(mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 &&
	      mm->has_iommu && mm->use_v3_custom_iova)) {
		struct aipu_mem_region_obj *obj;
		struct aipu_mem_region *reg = NULL;
		u64 match_off = 0;
		int ret = -EINVAL;

		if (map_kva && !out_reg)
			return -EINVAL;

		mutex_lock(&mm->lock);
		if (mm->mem.head) {
			list_for_each_entry(obj, &mm->mem.head->list, list) {
				struct aipu_mem_region *cand = obj->reg;
				u64 off;

				if (!cand || cand->unlinked || dev_pa < cand->base_iova)
					continue;
				off = dev_pa - cand->base_iova;
				if (off > cand->bytes || len > cand->bytes - off)
					continue;
				if (cand->filp != filp)
					continue;
				if (!kref_get_unless_zero(&cand->kref))
					continue;
				reg = cand;
				match_off = off;
				ret = 0;
				break;
			}
		}
		mutex_unlock(&mm->lock);

		if (ret)
			return ret;

		if (map_kva && !reg->base_va) {
			aipu_mm_region_put(reg);
			return -EFAULT;
		}
		if (out_kva)
			*out_kva = (char *)reg->base_va + match_off;
		if (out_avail)
			*out_avail = reg->bytes - match_off;
		if (out_reg)
			*out_reg = reg;
		else
			aipu_mm_region_put(reg);
		return 0;
	}

	if (map_kva && !out_buf)
		return -EINVAL;

	for (asid = 0; asid < ZHOUYI_ASID_COUNT; asid++) {
		u64 asid_limit;
		void *kva = NULL;
		u64 avail = 0;
		bool found = false;

		if (require_tcb_type && asid != AIPU_BUF_ASID_0)
			continue;

		iova = aipu_mm_v3_pa_to_iova(mm, dev_pa, asid);
		if (!iova)
			continue;

		asid_limit = mm->asid_iova[asid].iova_base + mm->asid_iova[asid].iova_size;
		if (check_add_overflow(iova, len, &iova_end) || iova_end > asid_limit)
			continue;

		buffer = aipu_mm_v3_get_buffer_by_iova(mm, iova, filp);
		if (!buffer)
			continue;

		if (buffer->asid != asid) {
			aipu_mm_v3_buffer_put(buffer);
			continue;
		}
		if (require_tcb_type &&
		    (buffer->data_type != AIPU_MM_DATA_TYPE_TCB ||
		     buffer->asid != AIPU_BUF_ASID_0)) {
			aipu_mm_v3_buffer_put(buffer);
			return -EINVAL;
		}
		if (iova < buffer->iova_start ||
		    iova - buffer->iova_start > buffer->iova_size ||
		    len > buffer->iova_size - (iova - buffer->iova_start)) {
			aipu_mm_v3_buffer_put(buffer);
			return -EINVAL;
		}

		mutex_lock(&buffer->phy_mutex);
		list_for_each_entry(block, &buffer->phy_blocks, list) {
			u64 off;

			if (iova < block->iova_start)
				continue;
			off = iova - block->iova_start;
			if (off > block->size || len > block->size - off)
				continue;

			if (map_kva) {
				void *base_kva = aipu_mm_v3_block_kva(mm, block);

				if (!base_kva) {
					mutex_unlock(&buffer->phy_mutex);
					aipu_mm_v3_buffer_put(buffer);
					return -EFAULT;
				}
				kva = (char *)base_kva + off;
			}
			avail = block->size - off;
			found = true;
			break;
		}
		mutex_unlock(&buffer->phy_mutex);

		if (!found) {
			aipu_mm_v3_buffer_put(buffer);
			return -EINVAL;
		}

		if (out_buf)
			*out_buf = buffer;
		else
			aipu_mm_v3_buffer_put(buffer);
		if (out_kva)
			*out_kva = kva;
		if (out_avail)
			*out_avail = avail;
		return 0;
	}

	return -EINVAL;
}

int aipu_mm_v3_pin_dma_buf_backing(struct aipu_memory_manager *mm, u64 dev_pa, u32 asid,
				   struct aipu_iova_buffer **out_buf, void **out_va,
				   struct page ***out_pages, u32 *out_page_count)
{
	struct aipu_iova_buffer *buffer;
	struct aipu_phy_block *block;
	u64 iova;
	int ret = -EINVAL;

	if (!mm || !mm->use_v3_custom_iova || !out_buf || !out_va ||
	    !out_pages || !out_page_count || asid >= ZHOUYI_ASID_COUNT)
		return -EINVAL;

	*out_buf = NULL;
	*out_va = NULL;
	*out_pages = NULL;
	*out_page_count = 0;

	iova = aipu_mm_v3_pa_to_iova(mm, dev_pa, asid);
	if (!iova)
		return -EINVAL;

	buffer = aipu_mm_v3_get_buffer_by_iova(mm, iova, NULL);
	if (!buffer)
		return -EINVAL;

	if (buffer->asid != asid) {
		aipu_mm_v3_buffer_put(buffer);
		return -EINVAL;
	}

	mutex_lock(&buffer->phy_mutex);
	list_for_each_entry(block, &buffer->phy_blocks, list) {
		if (iova >= block->iova_start && iova < block->iova_start + block->size) {
			void *kva = aipu_mm_v3_block_kva(mm, block);

			if (!kva) {
				ret = -EFAULT;
				break;
			}
			*out_va = (char *)kva + (iova - block->iova_start);
			*out_pages = block->pages;
			*out_page_count = block->page_count;
			ret = 0;
			break;
		}
	}
	mutex_unlock(&buffer->phy_mutex);

	if (ret) {
		aipu_mm_v3_buffer_put(buffer);
		return ret;
	}

	*out_buf = buffer;
	return 0;
}

/**
 * aipu_mm_v3_pa_to_iova - Convert device PA to IOVA
 * @mm: memory manager
 * @dev_pa: device physical address (asid_base + offset)
 * @asid: ASID
 * 
 * Return: IOVA address or 0 on error
 */
u64 aipu_mm_v3_pa_to_iova(struct aipu_memory_manager *mm, u64 dev_pa, u32 asid)
{
	struct aipu_asid_iova_info *asid_info;
	u64 asid_base;

	if (!mm || !mm->use_v3_custom_iova || asid >= ZHOUYI_ASID_COUNT)
		return 0;

	asid_info = &mm->asid_iova[asid];
	asid_base = asid_info->asid_base;

	/* Check if dev_pa is in valid range */
	if (dev_pa < asid_base ||
	    dev_pa >= asid_base + asid_info->iova_size) {
		return 0;
	}

	/* IOVA = offset = dev_pa - asid_base + iova_base */
	return (dev_pa - asid_base) + asid_info->iova_base;
}

/**
 * aipu_mm_v3_iova_to_pa - Convert IOVA to device PA
 * @mm: memory manager
 * @iova: IOVA address
 * @asid: ASID
 * 
 * Return: device PA or 0 on error
 */
u64 aipu_mm_v3_iova_to_pa(struct aipu_memory_manager *mm, u64 iova, u32 asid)
{
	struct aipu_asid_iova_info *asid_info;
	u64 offset;

	if (!mm || !mm->use_v3_custom_iova || asid >= ZHOUYI_ASID_COUNT)
		return 0;

	asid_info = &mm->asid_iova[asid];

	/* Check if IOVA is in valid range */
	if (iova < asid_info->iova_base ||
	    iova >= asid_info->iova_base + asid_info->iova_size) {
		return 0;
	}

	/* PA = asid_base + offset = asid_base + (iova - iova_base) */
	offset = iova - asid_info->iova_base;
	return asid_info->asid_base + offset;
}

/**
 * aipu_mm_v3_get_tcb_addr - Get TCB address (relative offset)
 * @mm: memory manager
 * @dev_pa: device physical address
 * @asid: ASID
 * 
 * Return: 32-bit relative offset for TCB
 */
u32 aipu_mm_v3_get_tcb_addr(struct aipu_memory_manager *mm, u64 dev_pa, u32 asid)
{
	struct aipu_asid_iova_info *asid_info;
	u64 offset;

	if (!mm || asid >= ZHOUYI_ASID_COUNT)
		return 0;

	asid_info = &mm->asid_iova[asid];

	if (dev_pa < asid_info->asid_base) {
		dev_err(mm->dev, "V3: dev_pa 0x%llx < asid_base 0x%llx\n",
			dev_pa, asid_info->asid_base);
		return 0;
	}

	offset = dev_pa - asid_info->asid_base;

	/* Check offset is within 32-bit range */
	if (offset >= 0x100000000ULL) {
		dev_err(mm->dev, "V3: offset 0x%llx exceeds 32-bit\n", offset);
		return 0;
	}

	return lower_32_bits(offset);
}

static void aipu_mm_v3_buffer_destroy_internal(struct aipu_iova_buffer *buffer)
{
	struct aipu_memory_manager *mm = buffer->mm;
	struct aipu_phy_block *block, *tmp;
	struct aipu_asid_iova_info *asid_info;
	struct iova_domain *iovad = &mm->iova_domain;
	bool any_short_unmap = false;
	u64 pa;

	if (!mm) {
		mutex_destroy(&buffer->phy_mutex);
		kfree(buffer);
		return;
	}

	pa = aipu_mm_v3_iova_to_pa(mm, buffer->iova_start, buffer->asid);
	if (pa)
		aipu_tcb_bufs_drop_range(mm, pa, pa + buffer->iova_size);

	mutex_lock(&buffer->phy_mutex);
	list_for_each_entry_safe(block, tmp, &buffer->phy_blocks, list) {
		if (block->iova_start && block->mapped_size && mm->iommu_domain) {
			size_t un = iommu_unmap(mm->iommu_domain,
						block->iova_start, block->mapped_size);

			if (un != block->mapped_size) {
				dev_err(mm->dev,
					"V3: short iommu_unmap 0x%zx of 0x%llx at IOVA 0x%llx; quarantining buffer\n",
					un, block->mapped_size, block->iova_start);
				any_short_unmap = true;
				continue;
			}
			block->mapped_size = 0;
		}

		if (block->va) {
			vunmap(block->va);
			block->va = NULL;
		}
		if (block->sgt.nents)
			sg_free_table(&block->sgt);
		if (block->pages && !block->bind_memory) {
			if (unlikely(READ_ONCE(mm->hw_dma_unquiesced))) {
				dev_err_once(mm->dev,
					     "V3: skipping page release for unquiesced DMA buffer\n");
			} else {
				aipu_dma_free_pages(block->pages, block->page_count);
			}
		}
		list_del(&block->list);
		kfree(block);
	}
	mutex_unlock(&buffer->phy_mutex);

	if (unlikely(any_short_unmap)) {
		/*
		 * Quarantine: preserve remaining phy_blocks (pages, sgt, va),
		 * IOVA reservation, and ASID quota until exclusive domain detach.
		 */
		buffer->quarantined = true;
		buffer->filp = NULL;
		mutex_lock(&mm->buffer_mutex);
		list_add_tail(&buffer->node, &mm->quarantined_buffers);
		mutex_unlock(&mm->buffer_mutex);
		return;
	}

	if (buffer->asid < ZHOUYI_ASID_COUNT) {
		asid_info = &mm->asid_iova[buffer->asid];
		spin_lock(&mm->asid_lock);
		if (asid_info->iova_used >= buffer->iova_size)
			asid_info->iova_used -= buffer->iova_size;
		else
			asid_info->iova_used = 0;
		spin_unlock(&mm->asid_lock);
	}

	free_iova(iovad, buffer->iova_start >> PAGE_SHIFT);

	dev_dbg(mm->dev, "V3: freed buffer IOVA 0x%llx size 0x%llx ASID %d\n",
		buffer->iova_start, buffer->iova_size, buffer->asid);

	mutex_destroy(&buffer->phy_mutex);
	kfree(buffer);
}

static void aipu_mm_v3_buffer_release(struct kref *kref)
{
	struct aipu_iova_buffer *buffer = container_of(kref, struct aipu_iova_buffer, kref);
	struct aipu_memory_manager *mm = buffer->mm;
	struct aipu_priv *aipu;
	unsigned long flags;

	if (!mm) {
		mutex_destroy(&buffer->phy_mutex);
		kfree(buffer);
		return;
	}

	aipu = container_of(mm, struct aipu_priv, mm);
	if (READ_ONCE(mm->hw_quiesced_for_teardown) ||
	    READ_ONCE(mm->hw_dma_unquiesced) ||
	    (READ_ONCE(mm->dma_res_writer) == current && !armchina_aipu_has_active_jobs(aipu))) {
		aipu_mm_v3_buffer_destroy_internal(buffer);
		return;
	}

	if (aipu_dma_res_write_trylock(mm)) {
		if (!armchina_aipu_has_active_jobs(aipu)) {
			aipu_mm_v3_buffer_destroy_internal(buffer);
			aipu_dma_res_write_unlock(mm);
			return;
		}
		aipu_dma_res_write_unlock(mm);
	}

	spin_lock_irqsave(&mm->deferred_reclaim_lock, flags);
	list_add_tail(&buffer->node, &mm->deferred_buffers);
	atomic_inc(&mm->deferred_reclaim_pending);
	spin_unlock_irqrestore(&mm->deferred_reclaim_lock, flags);

	smp_mb();
	if (!armchina_aipu_has_active_jobs(aipu))
		armchina_aipu_schedule_deferred_reclaim(aipu);
}

static void aipu_mm_v3_cleanup_quarantine(struct aipu_memory_manager *mm, bool domain_detached)
{
	struct aipu_iova_buffer *buffer, *btmp;
	struct aipu_phy_block *block, *ptmp;
	LIST_HEAD(pending);
	LIST_HEAD(stray);

	if (!mm || !mm->use_v3_custom_iova)
		return;

	/* First unlink any stray buffers still on buffer_list at module teardown. */
	mutex_lock(&mm->buffer_mutex);
	list_for_each_entry_safe(buffer, btmp, &mm->buffer_list, node) {
		aipu_buffer_tree_erase(mm, buffer);
		buffer->unlinked = true;
		if (mm->buffer_count)
			mm->buffer_count--;
		list_move_tail(&buffer->node, &stray);
	}
	mutex_unlock(&mm->buffer_mutex);

	list_for_each_entry_safe(buffer, btmp, &stray, node) {
		list_del_init(&buffer->node);
		aipu_mm_v3_buffer_put(buffer);
	}

	/*
	 * Before exclusive domain detach, retry unmapping exact owned extents.
	 * After exclusive domain detach+free (domain_detached == true), the SMMU
	 * STE and private page tables are completely invalidated, so remaining
	 * quarantined backing memory can be released safely with zero leaks.
	 */
	mutex_lock(&mm->buffer_mutex);
	list_splice_init(&mm->quarantined_buffers, &pending);
	mutex_unlock(&mm->buffer_mutex);

	list_for_each_entry_safe(buffer, btmp, &pending, node) {
		bool recovered = true;

		list_del_init(&buffer->node);
		mutex_lock(&buffer->phy_mutex);
		list_for_each_entry_safe(block, ptmp, &buffer->phy_blocks, list) {
			if (!domain_detached && block->iova_start && block->mapped_size &&
			    mm->iommu_domain &&
			    !aipu_mm_v3_retry_unmap_range(mm->iommu_domain,
							  block->iova_start,
							  block->mapped_size)) {
				recovered = false;
				continue;
			}
			block->mapped_size = 0;
			if (block->va) {
				vunmap(block->va);
				block->va = NULL;
			}
			if (block->sgt.nents)
				sg_free_table(&block->sgt);
			if (block->pages && !block->bind_memory) {
				if (unlikely(READ_ONCE(mm->hw_dma_unquiesced))) {
					dev_err_once(mm->dev,
						     "V3: skipping quarantined page release for unquiesced DMA\n");
				} else {
					aipu_dma_free_pages(block->pages, block->page_count);
				}
			}
			list_del(&block->list);
			kfree(block);
		}
		mutex_unlock(&buffer->phy_mutex);

		if (!recovered) {
			mutex_lock(&mm->buffer_mutex);
			list_add_tail(&buffer->node, &mm->quarantined_buffers);
			mutex_unlock(&mm->buffer_mutex);
			continue;
		}

		if (buffer->asid < ZHOUYI_ASID_COUNT) {
			struct aipu_asid_iova_info *asid_info = &mm->asid_iova[buffer->asid];

			spin_lock(&mm->asid_lock);
			if (asid_info->iova_used >= buffer->iova_size)
				asid_info->iova_used -= buffer->iova_size;
			else
				asid_info->iova_used = 0;
			spin_unlock(&mm->asid_lock);
		}
		free_iova(&mm->iova_domain, buffer->iova_start >> PAGE_SHIFT);
		mutex_destroy(&buffer->phy_mutex);
		kfree(buffer);
	}
}

void aipu_mm_v3_destroy_buffer_now(struct aipu_memory_manager *mm,
				   struct aipu_iova_buffer *buffer)
{
	aipu_mm_v3_unlink_and_put_buffer(mm, buffer);
}

void aipu_mm_v3_free_iova_buffer(struct aipu_memory_manager *mm,
				 struct aipu_iova_buffer *buffer)
{
	aipu_mm_v3_unlink_and_put_buffer(mm, buffer);
}

/**
 * aipu_mm_v3_free_buffers_by_filp - Free all buffers belonging to a file (allocation-free)
 */
void aipu_mm_v3_free_buffers_by_filp(struct aipu_memory_manager *mm,
				     struct file *filp)
{
	struct aipu_iova_buffer *buffer, *tmp;
	LIST_HEAD(to_free);
	int count = 0;

	if (!mm || !mm->use_v3_custom_iova || !filp)
		return;

	/* Detach matching buffers onto a local list without allocating memory. */
	mutex_lock(&mm->buffer_mutex);
	list_for_each_entry_safe(buffer, tmp, &mm->buffer_list, node) {
		if (buffer->filp == filp && !buffer->unlinked) {
			buffer->unlinked = true;
			aipu_buffer_tree_erase(mm, buffer);
			if (mm->buffer_count)
				mm->buffer_count--;
			list_move_tail(&buffer->node, &to_free);
			count++;
		}
	}
	mutex_unlock(&mm->buffer_mutex);

	list_for_each_entry_safe(buffer, tmp, &to_free, node) {
		list_del_init(&buffer->node);
		aipu_mm_v3_buffer_put(buffer);
	}

	if (count)
		dev_dbg(mm->dev, "V3: detached %d buffers for filp\n", count);
}


/*
 * Zero-copy weights (V3 custom IOVA).
 *
 * A model whose weights exceed the NPU's 3 GB window used to copy each layer into window buffers every
 * token: the CPU read and wrote every weight byte, competing with the NPU for DDR. Here the weights live
 * once in host memory (aipu_wbuf: 2 MiB chunks, outside the window, filled by the process through a
 * write-combine mmap), and a window range (aipu_slot) is re-pointed at a layer's chunks per token: one
 * SMMU block entry per chunk and one TLB invalidation, no data movement, no per-token cache maintenance.
 *
 * Ordering is the caller's: a slot must not be re-mapped while a submitted job still reads it. iommu_unmap
 * returns after the SMMU's TLB invalidation has completed, so a job submitted after SLOT_MAP returns sees
 * only the new mapping.
 */
/* Testing: every weight-buffer unit as 512 order-0 pages (the fallback when no 2 MiB block is free). */
static bool wbuf_force_small;
module_param(wbuf_force_small, bool, 0644);
MODULE_PARM_DESC(wbuf_force_small, "zero-copy weight buffers: always use 4 KiB pages (tests the fallback)");

static bool aipu_wslot_supported(struct aipu_memory_manager *mm)
{
	return mm && mm->version == AIPU_ISA_VERSION_ZHOUYI_V3 && mm->has_iommu && mm->use_v3_custom_iova;
}

static struct aipu_wbuf *aipu_wbuf_find(struct aipu_memory_manager *mm, u64 id, struct file *filp)
{
	struct aipu_wbuf *w;

	list_for_each_entry(w, &mm->wbufs, node)
		if (w->id == id && w->filp == filp)
			return w;
	return NULL;
}

static struct aipu_slot *aipu_slot_find(struct aipu_memory_manager *mm, u64 id, struct file *filp)
{
	struct aipu_slot *sl;

	list_for_each_entry(sl, &mm->slots, node)
		if (sl->id == id && sl->filp == filp)
			return sl;
	return NULL;
}

#define AIPU_WUNIT_PAGES	(AIPU_WCHUNK >> PAGE_SHIFT)

static void aipu_wbuf_destroy(struct aipu_memory_manager *mm, struct aipu_wbuf *w)
{
	bool keep_pages = mm && READ_ONCE(mm->hw_dma_unquiesced);
	u32 i, j;

	if (unlikely(keep_pages))
		dev_err_once(mm->dev,
			     "V3: skipping page release for unquiesced weight buffer\n");

	for (i = 0; i < w->nchunks; i++) {
		if (w->chunks[i] && !keep_pages)
			__free_pages(w->chunks[i], get_order(AIPU_WCHUNK));
		if (w->small && w->small[i]) {
			if (!keep_pages) {
				for (j = 0; j < AIPU_WUNIT_PAGES; j++)
					if (w->small[i][j])
						__free_page(w->small[i][j]);
			}
			kvfree(w->small[i]);
		}
	}
	kvfree(w->small);
	kvfree(w->chunks);
	kfree(w);
}

/* A unit of 512 order-0 pages when no 2 MiB block is available: mapped with page entries instead of one block entry. */
static int aipu_wbuf_small_unit(struct aipu_wbuf *w, u32 i, void (*op)(void *, size_t))
{
	u32 j;

	w->small[i] = kvcalloc(AIPU_WUNIT_PAGES, sizeof(struct page *), GFP_KERNEL);
	if (!w->small[i])
		return -ENOMEM;
	for (j = 0; j < AIPU_WUNIT_PAGES; j++) {
		w->small[i][j] = alloc_page(GFP_KERNEL | __GFP_ZERO | __GFP_NOWARN);
		if (!w->small[i][j])
			return -ENOMEM;
		if (op)
			op(page_address(w->small[i][j]), PAGE_SIZE);
	}
	return 0;
}

int aipu_wbuf_alloc_user(struct aipu_memory_manager *mm, struct aipu_wbuf_req *req,
			 struct aipu_wbuf_req __user *ureq, struct file *filp)
{
	void (*op)(void *, size_t);
	struct aipu_wbuf *w;
	u64 n;
	u32 i, nbig, nchunks;

	if (!aipu_wslot_supported(mm))
		return -EOPNOTSUPP;
	if (!req->bytes || req->bytes > U64_MAX - (AIPU_WCHUNK - 1))
		return -EINVAL;
	n = DIV_ROUND_UP(req->bytes, (u64)AIPU_WCHUNK);
	if (n > (1ULL << (AIPU_WBUF_MMAP_SHIFT - 21)))	/* one mmap stride: 64 GiB */
		return -EINVAL;

	w = kzalloc(sizeof(*w), GFP_KERNEL);
	if (!w)
		return -ENOMEM;
	w->chunks = kvcalloc(n, sizeof(*w->chunks), GFP_KERNEL);
	w->small = kvcalloc(n, sizeof(*w->small), GFP_KERNEL);
	if (!w->chunks || !w->small) {
		kvfree(w->chunks);
		kvfree(w->small);
		kfree(w);
		return -ENOMEM;
	}
	w->nchunks = n;
	atomic_set(&w->mmaps, 0);

	/*
	 * Zeroed (nothing of the kernel's may reach the process) through the cacheable linear alias, then
	 * cleaned+invalidated: a dirty zero line evicted later would overwrite the weights the process
	 * writes through its non-cacheable mapping. Once per buffer, never per token.
	 */
	op = mm->cache_ops.flush_range_nb ? mm->cache_ops.flush_range_nb : mm->cache_ops.flush_range;
	for (i = 0; i < n; i++) {
		/* a 2 MiB block if one is free right now (no reclaim or compaction: those stall for long), else 512 pages */
		w->chunks[i] = wbuf_force_small ? NULL : alloc_pages(GFP_KERNEL | __GFP_ZERO | __GFP_NOWARN | __GFP_NORETRY,
									  get_order(AIPU_WCHUNK));
		if (w->chunks[i]) {
			w->nbig++;
			if (op)
				op(page_address(w->chunks[i]), AIPU_WCHUNK);
		} else if (aipu_wbuf_small_unit(w, i, op)) {
			dev_info(mm->dev, "WBUF_ALLOC: out of memory at unit %u of %llu\n", i, n);
			aipu_wbuf_destroy(mm, w);
			return -ENOMEM;
		}
		cond_resched();
	}
	if (mm->cache_ops.flush_barrier)
		mm->cache_ops.flush_barrier();

	/* Reserve ID while keeping w unpublished until copy_to_user commits. */
	mutex_lock(&mm->wslot_lock);
	if (mm->wslot_next_id >= AIPU_WBUF_MAX_ID) {
		mutex_unlock(&mm->wslot_lock);
		aipu_wbuf_destroy(mm, w);
		return -ENOSPC;
	}
	w->id = ++mm->wslot_next_id;
	w->filp = filp;
	req->id = w->id;
	req->mmap_offset = AIPU_WBUF_MMAP_BASE + (w->id << AIPU_WBUF_MMAP_SHIFT);
	nbig = w->nbig;
	nchunks = w->nchunks;
	if (!ureq)
		list_add_tail(&w->node, &mm->wbufs);
	mutex_unlock(&mm->wslot_lock);

	if (ureq) {
		if (copy_to_user(ureq, req, sizeof(*req))) {
			/* Never published, never mapped into any slot or VMA. */
			aipu_wbuf_destroy(mm, w);
			return -EFAULT;
		}
		mutex_lock(&mm->wslot_lock);
		list_add_tail(&w->node, &mm->wbufs);
		mutex_unlock(&mm->wslot_lock);
	}

	if (nbig < nchunks)
		dev_dbg(mm->dev,
			"WBUF_ALLOC: %u of %u units as 2 MiB blocks, the rest 4 KiB pages\n",
			nbig, nchunks);
	return 0;
}

int aipu_wbuf_alloc(struct aipu_memory_manager *mm, struct aipu_wbuf_req *req, struct file *filp)
{
	return aipu_wbuf_alloc_user(mm, req, NULL, filp);
}

int aipu_wbuf_free(struct aipu_memory_manager *mm, u64 id, struct file *filp)
{
	struct aipu_wbuf *w;
	int ret = 0;

	mutex_lock(&mm->wslot_lock);
	w = aipu_wbuf_find(mm, id, filp);
	if (!w)
		ret = -EINVAL;
	else if (w->slot_refs || atomic_read(&w->mmaps))
		ret = -EBUSY;		/* still mapped in a slot, or into the process */
	else
		list_del(&w->node);
	mutex_unlock(&mm->wslot_lock);
	if (!ret)
		aipu_wbuf_destroy(mm, w);
	return ret;
}

static void aipu_wbuf_vm_open(struct vm_area_struct *vma)
{
	struct aipu_wbuf *w = vma->vm_private_data;

	atomic_inc(&w->mmaps);
}

static void aipu_wbuf_vm_close(struct vm_area_struct *vma)
{
	struct aipu_wbuf *w = vma->vm_private_data;

	atomic_dec(&w->mmaps);
}

static const struct vm_operations_struct aipu_wbuf_vm_ops = {
	.open = aipu_wbuf_vm_open,
	.close = aipu_wbuf_vm_close,
};

/*
 * The CACHED read-only view (offset | AIPU_WBUF_MMAP_CACHED, PROT_READ): the CPU reads the weights through its caches.
 *
 * The NPU is not IO-coherent (with IOMMU_CACHE the two views diverge), so the NPU keeps reading DDR
 * through its non-cacheable SMMU entries and only the CPU's view changes. That is safe because neither side can make a
 * line this view would read go stale: the view is read-only (no dirty line can be written back over the weights), and
 * the NPU never writes a weight buffer. What remains is a line cached BEFORE the process wrote the buffer through its
 * write-combine view (the allocator's zeroing, or a speculative fill through the linear alias): it is invalidated here,
 * every chunk through the linear map, before the view exists. A write through the write-combine view after this call is
 * not seen through the cached one until it is mapped again -- fill the buffer first.
 */
static void aipu_wbuf_invalidate(struct aipu_memory_manager *mm, struct aipu_wbuf *w, u64 size)
{
	u64 done = 0, p;
	u32 i;

	for (i = 0; done < size; i++) {
		u64 len = min_t(u64, AIPU_WCHUNK, size - done);

		if (w->chunks[i])
			aipu_invalidate_range_nb(page_address(w->chunks[i]), len);
		else
			for (p = 0; p < len; p += PAGE_SIZE)
				aipu_invalidate_range_nb(page_address(w->small[i][p >> PAGE_SHIFT]), PAGE_SIZE);
		done += len;
		cond_resched();
	}
	mm->cache_ops.flush_barrier();
}

int aipu_wbuf_mmap(struct aipu_memory_manager *mm, struct vm_area_struct *vma, struct file *filp)
{
	u64 off = (u64)vma->vm_pgoff << PAGE_SHIFT, size = vma->vm_end - vma->vm_start, done = 0, rel;
	struct aipu_wbuf *w;
	bool cached;
	int ret = 0;
	u32 i;

	if (off < AIPU_WBUF_MMAP_BASE)
		return -EINVAL;
	rel = off - AIPU_WBUF_MMAP_BASE;
	cached = rel & AIPU_WBUF_MMAP_CACHED;
	rel &= ~AIPU_WBUF_MMAP_CACHED;
	if (rel & ((1ULL << AIPU_WBUF_MMAP_SHIFT) - 1))
		return -EINVAL;		/* a whole buffer from its start, nothing else */
	if (cached && (!aipu_invalidate_range_nb || !mm->cache_ops.flush_barrier))
		return -EOPNOTSUPP;	/* no way to drop the stale lines: no cached view */
	if (cached && (vma->vm_flags & VM_WRITE))
		return -EPERM;		/* read-only: a dirty line would be written back over the weights */
	mutex_lock(&mm->wslot_lock);
	w = aipu_wbuf_find(mm, rel >> AIPU_WBUF_MMAP_SHIFT, filp);
	if (!w || size > (u64)w->nchunks * AIPU_WCHUNK) {
		mutex_unlock(&mm->wslot_lock);
		return -EINVAL;
	}
	vm_flags_set(vma, VM_IO | VM_DONTEXPAND | VM_DONTDUMP);
	if (cached) {
		vm_flags_clear(vma, VM_MAYWRITE);			/* and no mprotect() to writable later */
		aipu_wbuf_invalidate(mm, w, size);			/* vm_page_prot stays Normal write-back */
	} else {
		vma->vm_page_prot = pgprot_dmacoherent(vma->vm_page_prot);	/* Normal-NC, as every buffer of this driver */
	}
	for (i = 0; done < size && !ret; i++) {
		u64 len = min_t(u64, AIPU_WCHUNK, size - done), p;

		if (w->chunks[i])
			ret = remap_pfn_range(vma, vma->vm_start + done, page_to_pfn(w->chunks[i]), len, vma->vm_page_prot);
		else
			for (p = 0; p < len && !ret; p += PAGE_SIZE)
				ret = remap_pfn_range(vma, vma->vm_start + done + p, page_to_pfn(w->small[i][p >> PAGE_SHIFT]),
						      PAGE_SIZE, vma->vm_page_prot);
		done += len;
	}
	if (!ret) {
		vma->vm_private_data = w;
		vma->vm_ops = &aipu_wbuf_vm_ops;
		atomic_inc(&w->mmaps);
	}
	mutex_unlock(&mm->wslot_lock);
	return ret;
}

static int aipu_slot_unmap_locked(struct aipu_memory_manager *mm, struct aipu_slot *sl)
{
	if (sl->mapped) {
		size_t un = iommu_unmap(mm->iommu_domain, sl->iova_start, sl->mapped);

		if (un != sl->mapped) {
			/*
			 * Poison immediately so no subsequent identical SLOT_MAP can
			 * treat this partially unmapped slot as a valid cache hit.
			 */
			sl->poisoned = true;
			dev_err(mm->dev,
				"SLOT_MAP: short unmap 0x%zx of 0x%llx at IOVA 0x%llx; slot %llu poisoned\n",
				un, sl->mapped, sl->iova_start, sl->id);
			return -EIO;
		}
	}
	if (sl->wbuf)
		sl->wbuf->slot_refs--;
	sl->mapped = 0;
	sl->wbuf_offset = 0;
	sl->wbuf = NULL;
	return 0;
}

int aipu_slot_alloc_user(struct aipu_memory_manager *mm, struct aipu_slot_req *req,
			 struct aipu_slot_req __user *ureq, struct file *filp)
{
	struct aipu_asid_iova_info *ai;
	unsigned long pfn_hi;
	struct aipu_slot *sl;
	u64 bytes, total, new_used;

	if (!aipu_wslot_supported(mm))
		return -EOPNOTSUPP;
	if (!req->bytes || req->bytes > U64_MAX - (AIPU_WCHUNK - 1))
		return -EINVAL;
	bytes = ALIGN(req->bytes, (u64)AIPU_WCHUNK);
	if (check_add_overflow(bytes, (u64)AIPU_WCHUNK, &total))
		return -EINVAL;
	ai = &mm->asid_iova[0];

	spin_lock(&mm->asid_lock);
	if (check_add_overflow(ai->iova_used, total, &new_used) || new_used > ai->iova_size) {
		spin_unlock(&mm->asid_lock);
		return -ENOMEM;
	}
	ai->iova_used = new_used;
	spin_unlock(&mm->asid_lock);

	sl = kzalloc(sizeof(*sl), GFP_KERNEL);
	if (!sl)
		goto err_unreserve;
	pfn_hi = ((ai->iova_base + ai->iova_size) >> PAGE_SHIFT) - 1;
	sl->iova = alloc_iova(&mm->iova_domain, total >> PAGE_SHIFT, pfn_hi, false);
	if (!sl->iova || ((u64)sl->iova->pfn_lo << PAGE_SHIFT) < ai->iova_base) {
		if (sl->iova)
			__free_iova(&mm->iova_domain, sl->iova);
		kfree(sl);
		goto err_unreserve;
	}
	sl->iova_start = ALIGN((u64)sl->iova->pfn_lo << PAGE_SHIFT, (u64)AIPU_WCHUNK);
	sl->bytes = bytes;
	sl->reserved = total;

	/* Verify entire slot IOVA range is unoccupied before publishing. */
	{
		u64 conflict_iova = 0;
		phys_addr_t conflict_pa = 0;

		if (unlikely(aipu_mm_v3_range_is_mapped(mm->iommu_domain, sl->iova_start, bytes,
							&conflict_iova, &conflict_pa))) {
			dev_err(mm->dev,
				"SLOT_ALLOC: IOVA conflict at 0x%llx (slot 0x%llx+0x%llx, pa %pa)\n",
				conflict_iova, sl->iova_start, bytes, &conflict_pa);
			__free_iova(&mm->iova_domain, sl->iova);
			kfree(sl);
			spin_lock(&mm->asid_lock);
			ai->iova_used -= total;
			spin_unlock(&mm->asid_lock);
			return -EBUSY;
		}
	}

	/* Reserve ID while keeping sl unpublished until copy_to_user commits. */
	mutex_lock(&mm->wslot_lock);
	if (mm->wslot_next_id == U64_MAX) {
		mutex_unlock(&mm->wslot_lock);
		__free_iova(&mm->iova_domain, sl->iova);
		kfree(sl);
		spin_lock(&mm->asid_lock);
		ai->iova_used -= total;
		spin_unlock(&mm->asid_lock);
		return -ENOSPC;
	}
	sl->id = ++mm->wslot_next_id;
	sl->filp = filp;
	req->id = sl->id;
	req->pa = aipu_mm_v3_iova_to_pa(mm, sl->iova_start, 0);
	if (!ureq)
		list_add_tail(&sl->node, &mm->slots);
	mutex_unlock(&mm->wslot_lock);

	if (ureq) {
		if (copy_to_user(ureq, req, sizeof(*req))) {
			/* Never published, never mapped in IOMMU (sl->mapped == 0). */
			__free_iova(&mm->iova_domain, sl->iova);
			kfree(sl);
			spin_lock(&mm->asid_lock);
			ai->iova_used -= total;
			spin_unlock(&mm->asid_lock);
			return -EFAULT;
		}
		mutex_lock(&mm->wslot_lock);
		list_add_tail(&sl->node, &mm->slots);
		mutex_unlock(&mm->wslot_lock);
	}
	return 0;

err_unreserve:
	spin_lock(&mm->asid_lock);
	ai->iova_used -= total;
	spin_unlock(&mm->asid_lock);
	return -ENOMEM;
}

int aipu_slot_alloc(struct aipu_memory_manager *mm, struct aipu_slot_req *req, struct file *filp)
{
	return aipu_slot_alloc_user(mm, req, NULL, filp);
}

static int aipu_slot_destroy_locked(struct aipu_memory_manager *mm, struct aipu_slot *sl)
{
	int ret;

	ret = aipu_slot_unmap_locked(mm, sl);
	if (ret)
		return ret;
	list_del(&sl->node);
	__free_iova(&mm->iova_domain, sl->iova);
	spin_lock(&mm->asid_lock);
	mm->asid_iova[0].iova_used -= sl->reserved;
	spin_unlock(&mm->asid_lock);
	kfree(sl);
	return 0;
}

int aipu_slot_free(struct aipu_memory_manager *mm, u64 id, struct file *filp)
{
	struct aipu_slot *sl;
	int ret = 0;

	mutex_lock(&mm->wslot_lock);
	sl = aipu_slot_find(mm, id, filp);
	if (sl)
		ret = aipu_slot_destroy_locked(mm, sl);
	else
		ret = -EINVAL;
	mutex_unlock(&mm->wslot_lock);
	return ret;
}

#define AIPU_SLOT_INLINE_SGL    16
#define AIPU_SLOT_MAX_RUN_BYTES SZ_1G

struct aipu_slot_run_iter {
	struct aipu_wbuf *w;
	u64 chunk_idx;
	u64 end_chunk;
	u32 page_idx;
};

static bool aipu_slot_next_run(struct aipu_slot_run_iter *it,
			       struct page **out_page,
			       phys_addr_t *out_pa,
			       size_t *out_len)
{
	struct page *run_page = NULL;
	phys_addr_t run_pa = 0;
	size_t run_len = 0;

	while (it->chunk_idx < it->end_chunk) {
		struct page *seg_page;
		phys_addr_t seg_pa;
		size_t seg_len;

		if (it->w->chunks[it->chunk_idx]) {
			seg_page = it->w->chunks[it->chunk_idx];
			seg_len = AIPU_WCHUNK;
		} else {
			seg_page = it->w->small[it->chunk_idx][it->page_idx];
			seg_len = PAGE_SIZE;
		}
		seg_pa = page_to_phys(seg_page);

		if (!run_page) {
			run_page = seg_page;
			run_pa = seg_pa;
			run_len = seg_len;
		} else if (seg_pa == run_pa + run_len &&
			   seg_page == run_page + (run_len >> PAGE_SHIFT) &&
			   run_len + seg_len <= AIPU_SLOT_MAX_RUN_BYTES) {
			run_len += seg_len;
		} else {
			break;
		}

		if (it->w->chunks[it->chunk_idx]) {
			it->chunk_idx++;
			it->page_idx = 0;
		} else {
			it->page_idx++;
			if (it->page_idx == AIPU_WUNIT_PAGES) {
				it->chunk_idx++;
				it->page_idx = 0;
			}
		}
	}

	if (!run_page)
		return false;

	*out_page = run_page;
	*out_pa = run_pa;
	*out_len = run_len;
	return true;
}

static int aipu_slot_map_runs_direct(struct aipu_memory_manager *mm, struct aipu_slot *sl,
				     struct aipu_wbuf *w, u64 first, u64 nchunks, u64 *done_out)
{
	struct aipu_slot_run_iter it = {
		.w = w,
		.chunk_idx = first,
		.end_chunk = first + nchunks,
		.page_idx = 0,
	};
	struct page *run_page;
	phys_addr_t run_pa;
	size_t run_len;
	u64 done = 0;
	int ret = 0;

	while (aipu_slot_next_run(&it, &run_page, &run_pa, &run_len)) {
		ret = iommu_map(mm->iommu_domain, sl->iova_start + done, run_pa, run_len,
				IOMMU_READ | IOMMU_WRITE, GFP_KERNEL);
		if (ret)
			break;
		done += run_len;
	}

	*done_out = done;
	return ret;
}

static int aipu_slot_map_runs(struct aipu_memory_manager *mm, struct aipu_slot *sl,
			      struct aipu_wbuf *w, u64 first, u64 nchunks, u64 bytes,
			      u64 *done_out)
{
	struct aipu_slot_run_iter it = {
		.w = w,
		.chunk_idx = first,
		.end_chunk = first + nchunks,
		.page_idx = 0,
	};
	struct page *run_page;
	phys_addr_t run_pa, first_pa = 0;
	size_t run_len, first_len = 0;
	unsigned int nruns = 0;
	ssize_t mapped;
	int ret;

	*done_out = 0;

	while (aipu_slot_next_run(&it, &run_page, &run_pa, &run_len)) {
		if (!nruns) {
			first_pa = run_pa;
			first_len = run_len;
		}
		nruns++;
	}

	if (!nruns)
		return 0;

	if (nruns == 1) {
		ret = iommu_map(mm->iommu_domain, sl->iova_start, first_pa, first_len,
				IOMMU_READ | IOMMU_WRITE, GFP_KERNEL);
		if (!ret)
			*done_out = first_len;
		return ret;
	}

	it.chunk_idx = first;
	it.end_chunk = first + nchunks;
	it.page_idx = 0;

	if (nruns <= AIPU_SLOT_INLINE_SGL) {
		struct scatterlist sgl[AIPU_SLOT_INLINE_SGL];
		unsigned int idx = 0;

		sg_init_table(sgl, nruns);
		while (aipu_slot_next_run(&it, &run_page, &run_pa, &run_len))
			sg_set_page(&sgl[idx++], run_page, (unsigned int)run_len, 0);
		WARN_ON_ONCE(idx != nruns);

		mapped = iommu_map_sg(mm->iommu_domain, sl->iova_start, sgl, nruns,
				      IOMMU_READ | IOMMU_WRITE, GFP_KERNEL);
	} else {
		struct sg_table sgt;
		struct scatterlist *sg;
		unsigned int idx = 0;

		if (sg_alloc_table(&sgt, nruns, GFP_KERNEL))
			return aipu_slot_map_runs_direct(mm, sl, w, first, nchunks, done_out);

		sg = sgt.sgl;
		while (aipu_slot_next_run(&it, &run_page, &run_pa, &run_len)) {
			sg_set_page(sg, run_page, (unsigned int)run_len, 0);
			sg = sg_next(sg);
			idx++;
		}
		WARN_ON_ONCE(idx != nruns);

		mapped = iommu_map_sg(mm->iommu_domain, sl->iova_start, sgt.sgl, nruns,
				      IOMMU_READ | IOMMU_WRITE, GFP_KERNEL);
		sg_free_table(&sgt);
	}

	if (mapped < 0)
		return (int)mapped;
	if ((u64)mapped != bytes) {
		*done_out = (u64)mapped;
		return -EIO;
	}

	*done_out = bytes;
	return 0;
}

int aipu_slot_map(struct aipu_memory_manager *mm, struct aipu_slot_map *map, struct file *filp,
		  bool has_active_jobs)
{
	struct aipu_slot *sl;
	struct aipu_wbuf *w = NULL;
	u64 bytes, first, nchunks, end_off, wbuf_bytes, done = 0;
	int ret = 0;

	if (!aipu_wslot_supported(mm))
		return -EOPNOTSUPP;
	if (map->bytes > U64_MAX - (AIPU_WCHUNK - 1))
		return -EINVAL;
	bytes = ALIGN(map->bytes, (u64)AIPU_WCHUNK);

	mutex_lock(&mm->wslot_lock);
	sl = aipu_slot_find(mm, map->slot_id, filp);
	if (!sl) {
		ret = -EINVAL;
		goto out;
	}
	if (unlikely(sl->poisoned)) {
		ret = -EIO;
		goto out;
	}
	if (!bytes) {
		if (!sl->mapped && !sl->wbuf)
			goto out;
		if (has_active_jobs) {
			ret = -EBUSY;
			goto out;
		}
		ret = aipu_slot_unmap_locked(mm, sl);
		goto out;
	}

	w = aipu_wbuf_find(mm, map->wbuf_id, filp);
	if (!w || (map->offset & (AIPU_WCHUNK - 1)) || bytes > sl->bytes ||
	    check_mul_overflow((u64)w->nchunks, (u64)AIPU_WCHUNK, &wbuf_bytes) ||
	    check_add_overflow(map->offset, bytes, &end_off) ||
	    end_off > wbuf_bytes) {
		ret = -EINVAL;
		goto out;
	}

	/* Identical active mapping: zero SMMU work and safe even with live jobs. */
	if (sl->wbuf == w && sl->wbuf_offset == map->offset && sl->mapped == bytes)
		goto out;

	/* Refuse any mapping mutation while jobs owned by this fd remain live. */
	if (has_active_jobs) {
		ret = -EBUSY;
		goto out;
	}

	ret = aipu_slot_unmap_locked(mm, sl);	/* old mapping and TLB entries gone before new map */
	if (ret)
		goto out;

	first = map->offset / AIPU_WCHUNK;
	nchunks = bytes / AIPU_WCHUNK;
	ret = aipu_slot_map_runs(mm, sl, w, first, nchunks, bytes, &done);
	if (ret) {
		dev_err(mm->dev, "SLOT_MAP: iommu map failed at IOVA 0x%llx (%d)\n",
			sl->iova_start + done, ret);
		if (done)
			iommu_unmap(mm->iommu_domain, sl->iova_start, done);

		/*
		 * Verify zero residual translations across the full attempted
		 * slot span even when iommu_map_sg() returned negative (done==0).
		 * If any translation cannot be cleared, poison the slot and
		 * retain the new WBUF reference until exclusive domain detach.
		 */
		if (!aipu_mm_v3_clear_failed_map(mm->iommu_domain, sl->iova_start, bytes)) {
			dev_err(mm->dev,
				"SLOT_MAP: residual translations at IOVA 0x%llx+0x%llx; poisoning slot %llu and retaining wbuf %llu\n",
				sl->iova_start, bytes, sl->id, w->id);
			sl->poisoned = true;
			sl->mapped = bytes;
			sl->wbuf = w;
			sl->wbuf_offset = map->offset;
			w->slot_refs++;
			ret = -EIO;
		} else {
			sl->mapped = 0;
			sl->wbuf = NULL;
			sl->wbuf_offset = 0;
		}
		goto out;
	}
	sl->mapped = bytes;
	sl->wbuf_offset = map->offset;
	sl->wbuf = w;
	w->slot_refs++;
out:
	mutex_unlock(&mm->wslot_lock);
	return ret;
}

/* fd close: every slot (unmapping it), then every weight buffer. mmap()s hold the file, so none is left. */
void aipu_wslot_release(struct aipu_memory_manager *mm, struct file *filp)
{
	struct aipu_slot *sl, *sn;
	struct aipu_wbuf *w, *wn;

	if (!mm || !mm->slots.next)
		return;
	mutex_lock(&mm->wslot_lock);
	list_for_each_entry_safe(sl, sn, &mm->slots, node) {
		if (sl->filp != filp)
			continue;
		if (aipu_slot_destroy_locked(mm, sl)) {
			/* Quarantine the slot IOVA and detach from closing filp rather than reusing broken PTEs. */
			dev_err(mm->dev,
				"SLOT_RELEASE: quarantining slot %llu (IOVA 0x%llx) after short unmap\n",
				sl->id, sl->iova_start);
			sl->filp = NULL;
		}
	}
	list_for_each_entry_safe(w, wn, &mm->wbufs, node) {
		if (w->filp != filp)
			continue;
		if (w->slot_refs) {
			dev_err(mm->dev,
				"WBUF_RELEASE: keeping wbuf %llu pinned (%u active slot refs after short unmap)\n",
				w->id, w->slot_refs);
			w->filp = NULL;
			continue;
		}
		list_del(&w->node);
		aipu_wbuf_destroy(mm, w);
	}
	mutex_unlock(&mm->wslot_lock);
}

static void aipu_wslot_cleanup_all(struct aipu_memory_manager *mm, bool domain_detached)
{
	struct aipu_slot *sl, *sn;
	struct aipu_wbuf *w, *wn;

	if (!mm || !mm->slots.next)
		return;

	mutex_lock(&mm->wslot_lock);
	list_for_each_entry_safe(sl, sn, &mm->slots, node) {
		if (!domain_detached && sl->mapped && mm->iommu_domain &&
		    !aipu_mm_v3_retry_unmap_range(mm->iommu_domain, sl->iova_start, sl->mapped)) {
			continue;
		}
		if (sl->wbuf) {
			if (sl->wbuf->slot_refs)
				sl->wbuf->slot_refs--;
			sl->wbuf = NULL;
		}
		sl->mapped = 0;
		sl->wbuf_offset = 0;
		list_del(&sl->node);
		__free_iova(&mm->iova_domain, sl->iova);
		spin_lock(&mm->asid_lock);
		if (mm->asid_iova[0].iova_used >= sl->reserved)
			mm->asid_iova[0].iova_used -= sl->reserved;
		else
			mm->asid_iova[0].iova_used = 0;
		spin_unlock(&mm->asid_lock);
		kfree(sl);
	}
	list_for_each_entry_safe(w, wn, &mm->wbufs, node) {
		if (w->slot_refs || WARN_ON_ONCE(atomic_read(&w->mmaps)))
			continue;
		list_del(&w->node);
		aipu_wbuf_destroy(mm, w);
	}
	mutex_unlock(&mm->wslot_lock);
}
