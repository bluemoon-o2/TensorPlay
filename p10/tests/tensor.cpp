// Tensor core semantics: creation, shape/stride accessors, views, contiguity.

#include <gtest/gtest.h>

#include "Tensor.h"
#include "MaybeOwned.h"
#include "SmallVector.h"
#include "TensorIterator.h"
#include "Node.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <vector>

using namespace tensorplay;
namespace ops = tensorplay::tpx::ops;

namespace {
template <typename T>
std::vector<T> values(const Tensor& t) {
    const T* data = t.data_ptr<T>();
    return std::vector<T>(data, data + t.numel());
}
} // namespace

TEST(TensorTest, CreationAndMetadata) {
    Tensor t = ops::zeros({2, 3}, DType::Float32, Device(DeviceType::CPU));
    EXPECT_EQ(t.dim(), 2);
    EXPECT_EQ(t.numel(), 6);
    EXPECT_EQ(t.shape(), Size({2, 3}));
    EXPECT_EQ(t.dtype(), DType::Float32);
    EXPECT_EQ(t.device().type(), DeviceType::CPU);
    EXPECT_TRUE(t.is_contiguous());
    EXPECT_EQ(t.strides(), (std::vector<int64_t>{3, 1}));
    // Zero-initialized storage.
    for (float v : values<float>(t)) {
        EXPECT_EQ(v, 0.0f);
    }
}

TEST(TensorTest, EmptyTensorHasZeroNumel) {
    Tensor t = ops::empty({0, 4}, DType::Float32, Device(DeviceType::CPU));
    EXPECT_EQ(t.numel(), 0);
    EXPECT_EQ(t.dim(), 2);
}

TEST(TensorTest, ArangeValues) {
    Tensor t = ops::arange(Scalar(0), Scalar(6), Scalar(1), DType::Int64, Device(DeviceType::CPU));
    EXPECT_EQ(t.numel(), 6);
    std::vector<int64_t> expected = {0, 1, 2, 3, 4, 5};
    EXPECT_EQ(values<int64_t>(t), expected);
}

TEST(TensorTest, TransposeViewSharesStorage) {
    Tensor t = ops::reshape(ops::arange(Scalar(0), Scalar(6), Scalar(1), DType::Int64, Device(DeviceType::CPU)), {2, 3});
    Tensor v = ops::transpose(t, 0, 1);
    EXPECT_EQ(v.shape(), Size({3, 2}));
    EXPECT_EQ(v.strides(), (std::vector<int64_t>{1, 3}));
    EXPECT_FALSE(v.is_contiguous());
    // Views alias the same storage: writes through one are visible via the other.
    v.data_ptr<int64_t>()[0] = 99;
    EXPECT_EQ(t.data_ptr<int64_t>()[0], 99);
}

TEST(TensorTest, ExpandReportsZeroStride) {
    Tensor t = ops::ones({2, 1, 4}, DType::Float32, Device(DeviceType::CPU));
    Tensor e = ops::expand(t, {2, 3, 4});
    EXPECT_EQ(e.shape(), Size({2, 3, 4}));
    EXPECT_EQ(e.strides(), (std::vector<int64_t>{4, 0, 1}));
    EXPECT_EQ(e.numel(), 24);
}

TEST(TensorTest, CloneIsIndependent) {
    Tensor t = ops::ones({4}, DType::Float32, Device(DeviceType::CPU));
    Tensor c = ops::clone(t);
    c.data_ptr<float>()[0] = 7.0f;
    EXPECT_EQ(t.data_ptr<float>()[0], 1.0f);
}

TEST(TensorTest, MatmulValues) {
    Tensor a = ops::full({2, 2}, Scalar(2.0), DType::Float32, Device(DeviceType::CPU));
    Tensor b = ops::full({2, 2}, Scalar(3.0), DType::Float32, Device(DeviceType::CPU));
    Tensor r = ops::matmul(a, b);
    EXPECT_EQ(r.shape(), Size({2, 2}));
    // Each output element is 2*3 + 2*3.
    for (float v : values<float>(r)) {
        EXPECT_FLOAT_EQ(v, 12.0f);
    }
}

TEST(TensorTest, CompactPointerLayouts) {
    EXPECT_EQ(sizeof(Tensor), sizeof(void*));
    EXPECT_EQ(sizeof(Storage), sizeof(void*));
    EXPECT_EQ(sizeof(VariableVersion), sizeof(void*));
    EXPECT_EQ(sizeof(SizesAndStrides), 96u);
    EXPECT_LE(sizeof(TensorImpl), 216u);
}

TEST(TensorTest, SizesAndStridesHighRankTransitions) {
    // Inline -> heap -> resize heap -> copy/move/swap -> shrink to inline.
    SizesAndStrides s({2, 3});
    EXPECT_EQ(s.dim(), 2u);
    EXPECT_EQ(s.numel(), 6);

    s.resize({2, 1, 2, 1, 2, 3, 2});
    EXPECT_EQ(s.dim(), 7u);
    EXPECT_EQ(s.numel(), 48);
    EXPECT_TRUE(s.is_contiguous());

    SizesAndStrides copied(s);
    EXPECT_EQ(copied, s);
    EXPECT_EQ(copied.numel(), 48);

    SizesAndStrides moved(std::move(copied));
    EXPECT_EQ(moved.dim(), 7u);
    EXPECT_EQ(moved.numel(), 48);
    EXPECT_EQ(copied.dim(), 0u);

    SizesAndStrides small({4, 5});
    swap(moved, small);
    EXPECT_EQ(small.dim(), 7u);
    EXPECT_EQ(small.numel(), 48);
    EXPECT_EQ(moved.dim(), 2u);
    EXPECT_EQ(moved.numel(), 20);

    small.resize({3, 4});
    EXPECT_EQ(small.dim(), 2u);
    EXPECT_EQ(small.numel(), 12);
    EXPECT_EQ(small.stride(0), 4);
    EXPECT_EQ(small.stride(1), 1);
}

TEST(TensorTest, VariableVersionIntrusiveSharing) {
    VariableVersion v1;
    EXPECT_TRUE(v1.is_enabled());
    EXPECT_TRUE(v1.unique());
    EXPECT_EQ(v1.current_version(), 0u);

    VariableVersion v2 = v1;
    EXPECT_FALSE(v1.unique());
    EXPECT_TRUE(v1.shares_counter(v2));
    v1.bump();
    EXPECT_EQ(v2.current_version(), 1u);

    VariableVersion disabled(false);
    EXPECT_FALSE(disabled.is_enabled());
    EXPECT_TRUE(disabled.unique());
    disabled.bump();
    EXPECT_EQ(disabled.current_version(), 0u);
    EXPECT_THROW(disabled.set_version(1), std::runtime_error);
}

TEST(TensorTest, IntrusivePtrPyObjectPreservationHooks) {
    struct HookState {
        int increfs = 0;
        int decrefs = 0;
        int try_increfs = 0;
        bool allow_try_incref = true;
        void* expected_obj = nullptr;
    };
    static HookState state;
    state = HookState{};
    int sentinel = 0;
    state.expected_obj = &sentinel;

    const PyObjectHooks prev = get_pyobject_hooks();
    PyObjectHooks mock{};
    mock.incref = [](void* p) noexcept {
        if (p == state.expected_obj) ++state.increfs;
    };
    mock.decref = [](void* p) noexcept {
        if (p == state.expected_obj) ++state.decrefs;
    };
    mock.try_incref = [](const std::atomic<void*>* slot) noexcept -> bool {
        ++state.try_increfs;
        void* p = slot ? slot->load(std::memory_order_acquire) : nullptr;
        if (!state.allow_try_incref || p != state.expected_obj) return false;
        ++state.increfs;
        return true;
    };
    register_pyobject_hooks(mock);

    {
        auto impl = make_intrusive<TensorImpl>(
            std::vector<int64_t>{2, 2}, DType::Float32, Device(DeviceType::CPU));
        EXPECT_TRUE(impl.is_uniquely_owned());
        EXPECT_TRUE(impl->try_mark_pyobject_sole_owner());
        impl->set_pyobj_slot_relaxed(&sentinel);
        EXPECT_TRUE(impl->has_pyobject_preserved());

        // 1 -> 2 must incref wrapper once; 2 -> 3 must not.
        auto copy1 = impl;
        EXPECT_EQ(state.increfs, 1);
        EXPECT_EQ(state.decrefs, 0);
        {
            auto copy2 = copy1;
            EXPECT_EQ(state.increfs, 1);
            EXPECT_EQ(state.decrefs, 0);
        }
        // 3 -> 2 must not decref wrapper.
        EXPECT_EQ(state.decrefs, 0);

        // 2 -> 1 must decref wrapper once.
        copy1.reset();
        EXPECT_EQ(state.decrefs, 1);

        // Weak lock while strong == 1 invokes try_incref before raising strong to 2.
        weak_intrusive_ptr<TensorImpl> weak(impl);
        EXPECT_EQ(impl.weak_use_count(), 2u);
        {
            auto locked = weak.lock();
            ASSERT_TRUE(locked.defined());
            EXPECT_EQ(state.try_increfs, 1);
            EXPECT_EQ(state.increfs, 2);
            EXPECT_EQ(state.decrefs, 1);
        }
        EXPECT_EQ(state.decrefs, 2);

        // If try_incref rejects (simulating concurrent dealloc), lock fails safely.
        state.allow_try_incref = false;
        {
            auto locked = weak.lock();
            EXPECT_FALSE(locked.defined());
            EXPECT_EQ(state.try_increfs, 2);
            EXPECT_EQ(state.increfs, 2);
        }

        // Clearing slot and dropping strong 1 -> 0 must not decref wrapper;
        // lingering weak ref keeps shell alive until weak dies.
        impl->clear_pyobj_slot_if(&sentinel);
        impl.reset();
        EXPECT_EQ(state.decrefs, 2);
        EXPECT_TRUE(weak.expired());
    }

    register_pyobject_hooks(prev);
}

TEST(TensorTest, MaybeOwnedBorrowingSkipsRefcountAndPyObjectHooks) {
    struct HookCounts {
        int increfs = 0;
        int decrefs = 0;
        void* sentinel = nullptr;
    };
    static HookCounts counts;
    counts = HookCounts{};
    int sentinel = 0;
    counts.sentinel = &sentinel;

    const PyObjectHooks prev = get_pyobject_hooks();
    PyObjectHooks mock{};
    mock.incref = [](void* p) noexcept {
        if (p == counts.sentinel) ++counts.increfs;
    };
    mock.decref = [](void* p) noexcept {
        if (p == counts.sentinel) ++counts.decrefs;
    };
    register_pyobject_hooks(mock);

    {
        Tensor t({2, 3}, DType::Float32);
        ASSERT_TRUE(t.unsafeGetTensorImpl()->try_mark_pyobject_sole_owner());
        t.unsafeGetTensorImpl()->set_pyobj_slot_relaxed(&sentinel);
        ASSERT_EQ(t.unsafeGetTensorImpl().use_count(), 1u);

        // Borrowing via MaybeOwned must not touch refcounts or PyObject hooks.
        {
            auto borrowed = MaybeOwned<Tensor>::borrowed(t);
            EXPECT_TRUE(borrowed.unsafeIsBorrowed());
            EXPECT_EQ(t.unsafeGetTensorImpl().use_count(), 1u);
            EXPECT_EQ(counts.increfs, 0);
            EXPECT_EQ(counts.decrefs, 0);
            EXPECT_EQ(borrowed->numel(), 6);

            auto copied_borrow = borrowed;
            EXPECT_TRUE(copied_borrow.unsafeIsBorrowed());
            EXPECT_EQ(t.unsafeGetTensorImpl().use_count(), 1u);
            EXPECT_EQ(counts.increfs, 0);

            auto moved_borrow = std::move(copied_borrow);
            EXPECT_TRUE(moved_borrow.unsafeIsBorrowed());
            EXPECT_EQ(t.unsafeGetTensorImpl().use_count(), 1u);
            EXPECT_EQ(counts.increfs, 0);
        }
        EXPECT_EQ(t.unsafeGetTensorImpl().use_count(), 1u);
        EXPECT_EQ(counts.increfs, 0);
        EXPECT_EQ(counts.decrefs, 0);

        // TensorRef & OptionalTensorRef also preserve +0 refcount.
        {
            TensorRef ref(t);
            OptionalTensorRef opt_ref(t);
            std::optional<Tensor> empty_opt = std::nullopt;
            OptionalTensorRef empty_ref(empty_opt);
            EXPECT_FALSE(empty_ref.has_value());
            EXPECT_TRUE(opt_ref.has_value());
            EXPECT_EQ(ref->numel(), 6);
            EXPECT_EQ(opt_ref->numel(), 6);
            EXPECT_EQ(t.unsafeGetTensorImpl().use_count(), 1u);
            EXPECT_EQ(counts.increfs, 0);
            EXPECT_EQ(counts.decrefs, 0);
        }
        EXPECT_EQ(counts.increfs, 0);
        EXPECT_EQ(counts.decrefs, 0);

        // expect_contiguous() on an already-contiguous tensor borrows with +0.
        {
            auto contig = t.expect_contiguous();
            EXPECT_TRUE(contig.unsafeIsBorrowed());
            EXPECT_EQ(contig->data_ptr(), t.data_ptr());
            EXPECT_EQ(t.unsafeGetTensorImpl().use_count(), 1u);
            EXPECT_EQ(counts.increfs, 0);
            EXPECT_EQ(counts.decrefs, 0);
        }
        EXPECT_EQ(counts.increfs, 0);
        EXPECT_EQ(counts.decrefs, 0);

        // expect_contiguous() on a non-contiguous view materializes an owned copy.
        Tensor transposed = t.transpose(0, 1);
        EXPECT_FALSE(transposed.is_contiguous());
        {
            auto contig = transposed.expect_contiguous();
            EXPECT_FALSE(contig.unsafeIsBorrowed());
            EXPECT_TRUE(contig->is_contiguous());
            EXPECT_NE(contig->data_ptr(), transposed.data_ptr());
            EXPECT_EQ(contig->numel(), 6);
        }

        // Owned MaybeOwned<Tensor> transitions cleanly and rvalue * moves out.
        {
            auto owned = MaybeOwned<Tensor>::owned(Tensor({4}, DType::Float32));
            EXPECT_FALSE(owned.unsafeIsBorrowed());
            const TensorImpl* raw = owned->unsafeGetTensorImpl().get();
            Tensor extracted = *std::move(owned);
            EXPECT_EQ(extracted.unsafeGetTensorImpl().get(), raw);
            EXPECT_EQ(extracted.unsafeGetTensorImpl().use_count(), 1u);
        }

        t.unsafeGetTensorImpl()->clear_pyobj_slot_if(&sentinel);
    }

    // ExclusivelyOwned destroys sole-owner temporary cleanly without atomic dec.
    {
        ExclusivelyOwned<Tensor> excl(std::in_place, std::vector<int64_t>{3, 3}, DType::Float32);
        EXPECT_EQ(excl->numel(), 9);
        EXPECT_EQ(excl->unsafeGetTensorImpl().use_count(), 1u);
    }

    register_pyobject_hooks(prev);
}

TEST(TensorTest, NodeCompactLayoutAndPyObjSlot) {
    struct DummyNode : tensorplay::tpx::Node {
        tensorplay::tpx::variable_list apply(
            tensorplay::tpx::variable_list&& grads) override {
            return std::move(grads);
        }
    };

    EXPECT_LE(sizeof(tensorplay::tpx::Node), 96u);
    auto node = std::make_shared<DummyNode>();
    const tensorplay::tpx::Node& cnode = *node;
    EXPECT_FALSE(cnode.has_extra_state());
    EXPECT_TRUE(cnode.pre_hooks().empty());
    EXPECT_TRUE(cnode.post_hooks().empty());
    EXPECT_TRUE(cnode.const_tensor_pre_hooks().empty());
    EXPECT_TRUE(cnode.output_metas().empty());
    EXPECT_TRUE(cnode.forward_op_name().empty());
    // Const queries must not allocate cold ExtraState.
    EXPECT_FALSE(cnode.has_extra_state());

    // Lock-free embedded PyObjSlot CAS & clear semantics.
    int sentinel_a = 0;
    int sentinel_b = 0;
    EXPECT_EQ(node->load_pyobj(), nullptr);
    void* expected = nullptr;
    EXPECT_TRUE(node->cas_pyobj_slot(expected, &sentinel_a));
    EXPECT_EQ(node->load_pyobj(), &sentinel_a);
    expected = nullptr;
    EXPECT_FALSE(node->cas_pyobj_slot(expected, &sentinel_b));
    EXPECT_EQ(expected, &sentinel_a);
    node->clear_pyobj_slot_if(&sentinel_b);
    EXPECT_EQ(node->load_pyobj(), &sentinel_a);
    node->clear_pyobj_slot_if(&sentinel_a);
    EXPECT_EQ(node->load_pyobj(), nullptr);

    // Mutating cold metadata lazily creates ExtraState.
    node->set_forward_op_name("test_op");
    EXPECT_TRUE(node->has_extra_state());
    EXPECT_EQ(node->forward_op_name(), "test_op");
}

TEST(TensorTest, SmallVectorInlineAndSpillSemantics) {
    SmallVector<int, 4> sv;
    EXPECT_TRUE(sv.is_inline());
    for (int i = 0; i < 4; ++i) sv.push_back(i * 10);
    EXPECT_TRUE(sv.is_inline());
    EXPECT_EQ(sv.size(), 4u);

    // Growing past inline capacity spills cleanly to heap.
    sv.push_back(40);
    EXPECT_FALSE(sv.is_inline());
    EXPECT_EQ(sv.size(), 5u);
    EXPECT_EQ(sv[0], 0);
    EXPECT_EQ(sv[4], 40);

    sv.erase(sv.begin() + 2);
    EXPECT_EQ(sv.size(), 4u);
    EXPECT_EQ(sv[2], 30);

    SmallVector<int, 4> copied(sv);
    EXPECT_EQ(copied, sv);
    EXPECT_TRUE(copied.is_inline());  // 4 elements fit inline again

    SmallVector<int, 4> moved(std::move(sv));
    EXPECT_EQ(moved, copied);
    EXPECT_FALSE(moved.is_inline());
    EXPECT_TRUE(sv.empty());
}

TEST(TensorTest, TensorIteratorBorrowsWithoutPyObjectHookTraffic) {
    struct HookCounts {
        int increfs = 0;
        int decrefs = 0;
        void* objs[3]{nullptr, nullptr, nullptr};
    };
    static HookCounts counts;
    counts = HookCounts{};
    int s0 = 0, s1 = 0, s2 = 0;
    counts.objs[0] = &s0;
    counts.objs[1] = &s1;
    counts.objs[2] = &s2;

    const PyObjectHooks prev = get_pyobject_hooks();
    PyObjectHooks mock{};
    mock.incref = [](void* p) noexcept {
        for (void* q : counts.objs) {
            if (p == q) ++counts.increfs;
        }
    };
    mock.decref = [](void* p) noexcept {
        for (void* q : counts.objs) {
            if (p == q) ++counts.decrefs;
        }
    };
    register_pyobject_hooks(mock);

    {
        Tensor out({4, 4}, DType::Float32);
        Tensor a({4, 4}, DType::Float32);
        Tensor b({4, 4}, DType::Float32);
        ASSERT_TRUE(out.unsafeGetTensorImpl()->try_mark_pyobject_sole_owner());
        ASSERT_TRUE(a.unsafeGetTensorImpl()->try_mark_pyobject_sole_owner());
        ASSERT_TRUE(b.unsafeGetTensorImpl()->try_mark_pyobject_sole_owner());
        out.unsafeGetTensorImpl()->set_pyobj_slot_relaxed(&s0);
        a.unsafeGetTensorImpl()->set_pyobj_slot_relaxed(&s1);
        b.unsafeGetTensorImpl()->set_pyobj_slot_relaxed(&s2);

        {
            TensorIterator iter = TensorIterator::binary_op(out, a, b);
            EXPECT_EQ(iter.numel(), 16);
            EXPECT_EQ(out.unsafeGetTensorImpl().use_count(), 1u);
            EXPECT_EQ(a.unsafeGetTensorImpl().use_count(), 1u);
            EXPECT_EQ(b.unsafeGetTensorImpl().use_count(), 1u);
            EXPECT_EQ(counts.increfs, 0);
            EXPECT_EQ(counts.decrefs, 0);
        }

        EXPECT_EQ(counts.increfs, 0);
        EXPECT_EQ(counts.decrefs, 0);

        out.unsafeGetTensorImpl()->clear_pyobj_slot_if(&s0);
        a.unsafeGetTensorImpl()->clear_pyobj_slot_if(&s1);
        b.unsafeGetTensorImpl()->clear_pyobj_slot_if(&s2);
    }

    register_pyobject_hooks(prev);
}

TEST(TensorTest, StorageImplCompactCowAndPyObjPreservation) {
    static_assert(sizeof(StorageImpl) <= 96);

    // 1. Copy-on-write sharing via DataPtr context: shared -> private copy.
    Storage s1(4 * sizeof(float), getCPUAllocator());
    auto* p1 = s1.data<float>();
    p1[0] = 1.0f; p1[1] = 2.0f; p1[2] = 3.0f; p1[3] = 4.0f;

    Storage s2 = s1.share_bytes();
    EXPECT_TRUE(s1.is_shared());
    EXPECT_TRUE(s2.is_shared());
    EXPECT_EQ(s1.data(), s2.data());
    EXPECT_EQ(s2.nbytes(), s1.nbytes());

    // Materialize s2 while s1 is alive -> s2 gets private copy, s1 retains original bytes.
    s2.unsafeGetStorageImpl()->detach_bytes();
    EXPECT_FALSE(s2.is_shared());
    EXPECT_FALSE(s1.is_shared());
    EXPECT_NE(s1.data(), s2.data());
    EXPECT_FLOAT_EQ(s2.data<float>()[3], 4.0f);
    s2.data<float>()[0] = 99.0f;
    EXPECT_FLOAT_EQ(s1.data<float>()[0], 1.0f);

    // 2. Last-owner reclaim after peer dies -> zero-copy detach keeps exact pointer.
    void* orig_ptr = s1.data();
    {
        Storage s3 = s1.share_bytes();
        EXPECT_TRUE(s1.is_shared());
        EXPECT_EQ(s3.data(), orig_ptr);
    }
    EXPECT_FALSE(s1.is_shared());
    s1.unsafeGetStorageImpl()->detach_bytes();
    EXPECT_EQ(s1.data(), orig_ptr);
    EXPECT_FLOAT_EQ(s1.data<float>()[2], 3.0f);

    // 3. PyObject preservation hooks on intrusive_ptr<StorageImpl>.
    struct HookCounts {
        int increfs = 0;
        int decrefs = 0;
        void* obj = nullptr;
    };
    static HookCounts counts;
    counts = HookCounts{};
    int sentinel = 0;
    counts.obj = &sentinel;

    const PyObjectHooks prev = get_pyobject_hooks();
    PyObjectHooks mock{};
    mock.incref = [](void* p) noexcept { if (p == counts.obj) ++counts.increfs; };
    mock.decref = [](void* p) noexcept { if (p == counts.obj) ++counts.decrefs; };
    register_pyobject_hooks(mock);

    {
        Storage st(16, getCPUAllocator());
        auto* impl = st.unsafeGetStorageImpl().get();
        ASSERT_TRUE(impl->try_mark_pyobject_sole_owner());
        impl->set_pyobj_slot_relaxed(&sentinel);

        {
            Storage st_copy = st;  // 1 -> 2 triggers PyObject incref
            EXPECT_EQ(counts.increfs, 1);
            EXPECT_EQ(counts.decrefs, 0);
        }  // 2 -> 1 triggers PyObject decref
        EXPECT_EQ(counts.increfs, 1);
        EXPECT_EQ(counts.decrefs, 1);

        impl->clear_pyobj_slot_if(&sentinel);
    }

    register_pyobject_hooks(prev);
}
