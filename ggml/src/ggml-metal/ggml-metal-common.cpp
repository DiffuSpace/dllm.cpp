#include "ggml-metal-common.h"
#include "ggml-metal-device.h"

#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

bool ggml_metal_is_gate_up(const struct ggml_tensor * gate, const struct ggml_tensor * up, const struct ggml_tensor * glu) {
    if (gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU ||
        glu->src[0] != gate || glu->src[1] != up || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->op_params[1]) {
        return false;
    }

    const auto * x = gate->src[1];
    const auto * w = gate->src[0];
    return up->src[1] == x && up->src[2] == gate->src[2] && x->ne[1] == 1 && x->type == GGML_TYPE_F32 &&
           w->ne[0] == 2048 && w->ne[1] == 512 && w->ne[2] == 256 && gate->ne[1] == 8 && gate->ne[2] >= 128 &&
           w->type == GGML_TYPE_Q4_0 && up->src[0]->type == w->type && ggml_are_same_shape(w, up->src[0]) &&
           ggml_is_contiguous(w) && ggml_is_contiguous(up->src[0]) && ggml_is_contiguous(x) && ggml_is_contiguous(glu);
}

// represents a memory range (i.e. an interval from a starting address p0 to an ending address p1 in a given buffer pb)
// the type indicates whether it is a source range (i.e. ops read data from it) or a destination range (i.e. ops write data to it)
struct ggml_mem_range {
    uint64_t pb; // buffer id

    uint64_t p0; // begin
    uint64_t p1; // end

    ggml_mem_range_type pt;
};

struct ggml_mem_ranges {
    std::vector<ggml_mem_range> ranges;

    int debug = 0;
};

ggml_mem_ranges_t ggml_mem_ranges_init(int debug) {
    auto * res = new ggml_mem_ranges;

    res->ranges.reserve(256);
    res->debug = debug;

    return res;
}

void ggml_mem_ranges_free(ggml_mem_ranges_t mrs) {
    delete mrs;
}

void ggml_mem_ranges_reset(ggml_mem_ranges_t mrs) {
    mrs->ranges.clear();
}

static bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, ggml_mem_range mr) {
    mrs->ranges.push_back(mr);

    return true;
}

static ggml_mem_range ggml_mem_range_from_tensor(const ggml_tensor * tensor, ggml_mem_range_type pt) {
    // always use the base tensor
    tensor = tensor->view_src ? tensor->view_src : tensor;

    GGML_ASSERT(!tensor->view_src);

    ggml_mem_range mr;

    if (tensor->buffer) {
        // when the tensor is allocated, use the actual memory address range in the buffer
        //
        // take the actual allocated size with ggml_backend_buft_get_alloc_size()
        // this can be larger than the tensor size if the buffer type allocates extra memory
        // ref: https://github.com/ggml-org/llama.cpp/pull/15966
        mr = {
            /*.pb =*/ (uint64_t) tensor->buffer,
            /*.p0 =*/ (uint64_t) tensor->data,
            /*.p1 =*/ (uint64_t) tensor->data + ggml_backend_buft_get_alloc_size(tensor->buffer->buft, tensor),
            /*.pt =*/ pt,
        };
    } else {
        // otherwise, the pointer address is used as an unique id of the memory ranges
        //   that the tensor will be using when it is allocated
        mr = {
            /*.pb =*/ (uint64_t) tensor,
            /*.p0 =*/ 0,    //
            /*.p1 =*/ 1024, // [0, 1024) is a dummy range, not used
            /*.pt =*/ pt,
        };
    };

    return mr;
}

static ggml_mem_range ggml_mem_range_from_tensor_src(const ggml_tensor * tensor) {
    return ggml_mem_range_from_tensor(tensor, MEM_RANGE_TYPE_SRC);
}

static ggml_mem_range ggml_mem_range_from_tensor_dst(const ggml_tensor * tensor) {
    return ggml_mem_range_from_tensor(tensor, MEM_RANGE_TYPE_DST);
}

static bool ggml_mem_ranges_add_src(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_src(tensor);

    if (mrs->debug > 2) {
        GGML_LOG_DEBUG("%s: add src range buf=%lld, [%lld, %lld)\n", __func__, mr.pb, mr.p0, mr.p1);
    }

    return ggml_mem_ranges_add(mrs, mr);
}

static bool ggml_mem_ranges_add_dst(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_dst(tensor);

    if (mrs->debug > 2) {
        GGML_LOG_DEBUG("%s: add dst range buf=%lld, [%lld, %lld)\n", __func__, mr.pb, mr.p0, mr.p1);
    }

    return ggml_mem_ranges_add(mrs, mr);
}

bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            ggml_mem_ranges_add_src(mrs, tensor->src[i]);
        }
    }

    return ggml_mem_ranges_add_dst(mrs, tensor);
}

static bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, ggml_mem_range mr, bool half_open = false) {
    for (size_t i = 0; i < mrs->ranges.size(); i++) {
        const auto & cmp = mrs->ranges[i];

        // two memory ranges cannot intersect if they are in different buffers
        if (mr.pb != cmp.pb) {
            continue;
        }

        // intersecting source ranges are allowed
        if (mr.pt == MEM_RANGE_TYPE_SRC && cmp.pt == MEM_RANGE_TYPE_SRC) {
            continue;
        }

        if (mr.p0 < cmp.p1 && (mr.p1 > cmp.p0 || (!half_open && mr.p1 == cmp.p0))) {
            if (mrs->debug > 2) {
                GGML_LOG_DEBUG("%s: the %s range buf=%lld, [%lld, %lld) overlaps with a previous %s range buf=%lld, [%lld, %lld)\n",
                        __func__,
                        mr.pt == MEM_RANGE_TYPE_SRC ? "src" : "dst",
                        mr.pb, mr.p0, mr.p1,
                        cmp.pt == MEM_RANGE_TYPE_SRC ? "src" : "dst",
                        cmp.pb, cmp.p0, cmp.p1);
            }

            return false;
        }
    }

    return true;
}

static bool ggml_mem_ranges_check_src(ggml_mem_ranges_t mrs, const ggml_tensor * tensor, bool half_open = false) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_src(tensor);

    const bool res = ggml_mem_ranges_check(mrs, mr, half_open);

    return res;
}

static bool ggml_mem_ranges_check_dst(ggml_mem_ranges_t mrs, const ggml_tensor * tensor, bool half_open = false) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_dst(tensor);

    const bool res = ggml_mem_ranges_check(mrs, mr, half_open);

    return res;
}

bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    // Clover expert kernels access only the declared allocation. Two
    // adjacent allocations share no bytes. Keep all real hazards and
    // the default backend checks for the rest of the graph.
    const bool half_open = ggml_metal_clover_active() &&
                           (ggml_metal_expert_width(tensor) == 1 || ggml_metal_expert_width(tensor) == 6 ||
                            (tensor->op == GGML_OP_GLU && tensor->src[0]->view_src &&
                             ggml_metal_is_router_shared_projections(tensor->src[0]->view_src)));

    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            if (!ggml_mem_ranges_check_src(mrs, tensor->src[i], half_open)) {
                return false;
            }
        }
    }

    return ggml_mem_ranges_check_dst(mrs, tensor, half_open);
}

struct node_info {
    ggml_tensor * node;

    std::vector<ggml_tensor *> fused;
    const ggml_tensor *        other_output = nullptr;

    ggml_op op() const {
        return node->op;
    }

    const ggml_tensor * dst() const {
        return fused.empty() ? node : fused.back();
    }

    bool is_empty() const {
        return ggml_op_is_empty(node->op);
    }

    void add_fused(ggml_tensor * t) {
        fused.push_back(t);
    }
};

static std::vector<int> ggml_metal_graph_optimize_reorder(const std::vector<node_info> & nodes) {
    // In the single-block verifier, the input pack and route table only
    // read their declared sources and write their own output. Let the
    // existing range checks schedule them alongside the shared expert.
    // helper to add node src and dst ranges
    const auto & h_add = [](ggml_mem_ranges_t mrs, const node_info & node) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (node.node->src[i]) {
                if (!ggml_mem_ranges_add_src(mrs, node.node->src[i])) {
                    return false;
                }
            }
        }

        // keep track of the sources of the fused nodes as well
        for (const auto * fused : node.fused) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                if (fused->src[i]) {
                    if (!ggml_mem_ranges_add_src(mrs, fused->src[i])) {
                        return false;
                    }
                }
            }
        }

        return (!node.other_output || ggml_mem_ranges_add_dst(mrs, node.other_output)) &&
               ggml_mem_ranges_add_dst(mrs, node.dst());
    };

    // helper to check if a node can run concurrently with the existing set of nodes
    const auto & h_check = [](ggml_mem_ranges_t mrs, const node_info & node) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (node.node->src[i]) {
                if (!ggml_mem_ranges_check_src(mrs, node.node->src[i])) {
                    return false;
                }
            }
        }

        for (const auto * fused : node.fused) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                if (fused->src[i]) {
                    if (!ggml_mem_ranges_check_src(mrs, fused->src[i])) {
                        return false;
                    }
                }
            }
        }

        return (!node.other_output || ggml_mem_ranges_check_dst(mrs, node.other_output)) &&
               ggml_mem_ranges_check_dst(mrs, node.dst());
    };

    // perform reorders only across these types of ops
    // can be expanded when needed
    const auto & h_safe = [](ggml_op op) {
        switch (op) {
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID:
            case GGML_OP_ROPE:
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM:
            case GGML_OP_SUM_ROWS:
            case GGML_OP_SSM_CONV:
            case GGML_OP_SSM_SCAN:
            case GGML_OP_CLAMP:
            case GGML_OP_TRI:
            case GGML_OP_DIAG:
            case GGML_OP_MUL:
            case GGML_OP_ADD:
            case GGML_OP_SUB:
            case GGML_OP_DIV:
            case GGML_OP_GLU:
            case GGML_OP_SCALE:
            case GGML_OP_UNARY:
            case GGML_OP_GET_ROWS:
            case GGML_OP_SET_ROWS:
            case GGML_OP_SET:
            case GGML_OP_CPY:
            case GGML_OP_CONT:
            case GGML_OP_REPEAT:
                return true;
            default:
                return ggml_op_is_empty(op);
        }
    };

    const int n = nodes.size();

    std::vector<int> res;
    res.reserve(n);

    std::vector<bool> used(n, false);

    // the memory ranges for the set of currently concurrent nodes
    ggml_mem_ranges_t mrs0 = ggml_mem_ranges_init(0);

    // the memory ranges for the set of nodes that haven't been processed yet, when looking forward for a node to reorder
    ggml_mem_ranges_t mrs1 = ggml_mem_ranges_init(0);

    for (int i0 = 0; i0 < n; i0++) {
        if (used[i0]) {
            continue;
        }

        const auto & node0 = nodes[i0];

        // the node is not concurrent with the existing concurrent set, so we have to "put a barrier" (i.e reset mrs0)
        // but before we do that, look forward for some other nodes that can be added to the concurrent set mrs0
        //
        // note: we can always add empty nodes to the concurrent set as they don't read nor write anything
        if (!node0.is_empty() && !h_check(mrs0, node0)) {
            // this will hold the set of memory ranges from the nodes that haven't been processed yet
            // if a node is not concurrent with this set, we cannot reorder it
            ggml_mem_ranges_reset(mrs1);

            // initialize it with the current node
            h_add(mrs1, node0);

            // that many nodes forward to search for a concurrent node
            constexpr int N_FORWARD = 64;

            for (int i1 = i0 + 1; i1 < i0 + N_FORWARD && i1 < n; i1++) {
                if (used[i1]) {
                    continue;
                }

                const auto & node1 = nodes[i1];

                // disallow reordering of certain ops
                const bool verify_prep = ggml_metal_clover_active() && node1.op() == GGML_OP_CUSTOM && !node1.node->src[2] &&
                                         ggml_metal_expert_width(node1.node) == 6;
                if (!h_safe(node1.op()) && !verify_prep) {
                    break;
                }

                const bool is_empty = node1.is_empty();

                // to reorder a node and add it to the concurrent set, it has to be:
                //   + empty or concurrent with all nodes in the existing concurrent set (mrs0)
                //   + concurrent with all nodes prior to it that haven't been processed yet (mrs1)
                if ((is_empty || h_check(mrs0, node1)) && h_check(mrs1, node1)) {
                    // add the node to the existing concurrent set (i.e. reorder it for early execution)
                    h_add(mrs0, node1);
                    res.push_back(i1);

                    // mark as used, so we skip re-processing it later
                    used[i1] = true;
                } else {
                    // expand the set of nodes that haven't been processed yet
                    h_add(mrs1, node1);
                }
            }

            // finalize the concurrent set and begin a new one
            ggml_mem_ranges_reset(mrs0);
        }

        // expand the concurrent set with the current node
        {
            h_add(mrs0, node0);
            res.push_back(i0);
        }
    }

    ggml_mem_ranges_free(mrs0);
    ggml_mem_ranges_free(mrs1);

    return res;
}

bool ggml_metal_can_fuse_conv_history_copy(const ggml_cgraph * gf, int i) {
    if (i + 3 >= gf->n_nodes || !ggml_metal_is_ssm_conv_histories(gf->nodes[i])) {
        return false;
    }
    const auto * result = gf->nodes[i];
    const auto * values = gf->nodes[i + 1];
    const auto * histories = gf->nodes[i + 2];
    const auto * copy = gf->nodes[i + 3];
    if (values->view_src != result || histories->view_src != result || copy->src[0] != histories) {
        return false;
    }
    const ggml_op ops[] = { GGML_OP_CUSTOM, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY };
    const int indices[] = { i, i + 1, i + 2, i + 3 };
    const int outputs[] = { i + 1, i + 3 };
    return ggml_can_fuse_subgraph_ext(gf, indices, 4, ops, outputs, 2);
}

void ggml_graph_optimize(ggml_cgraph * gf) {
    constexpr int MAX_FUSE = 16;

    const int n = gf->n_nodes;

    enum ggml_op ops[MAX_FUSE];

    std::vector<node_info> nodes;
    nodes.reserve(gf->n_nodes);

    // Match one masked Clover block before the allocator assigns scratch
    // space. The input pack reads the normalized activation. The slot
    // table reads the router result. Neither needs the shared expert.
    if (ggml_metal_clover_active()) {
        for (int i = 0; i + 14 < n; ++i) {
            auto ** p = gf->nodes + i;
            if (!ggml_metal_is_router_shared_projections(p[0]) || ggml_metal_expert_width(p[14]) != 1) {
                continue;
            }
            const ggml_op pattern[] = {
                    GGML_OP_CUSTOM,  GGML_OP_VIEW,    GGML_OP_CUSTOM, GGML_OP_VIEW,   GGML_OP_VIEW,
                    GGML_OP_GLU,     GGML_OP_MUL_MAT, GGML_OP_VIEW,   GGML_OP_UNARY,  GGML_OP_MUL,
                    GGML_OP_RESHAPE, GGML_OP_CUSTOM,  GGML_OP_VIEW,   GGML_OP_CUSTOM, GGML_OP_CUSTOM,
            };
            bool match = true;
            for (int k = 1; k <= 14; ++k) {
                if (p[k]->op != pattern[k] || p[k]->buffer || p[k]->data) {
                    match = false;
                    break;
                }
            }
            if (!match || p[2]->type != GGML_TYPE_F32 || p[2]->ne[0] != 8 || p[2]->ne[1] != 16 || p[2]->ne[2] != 2 ||
                p[2]->src[0] != p[1] || p[1]->view_src != p[0] || p[3]->view_src != p[2] || p[4]->view_src != p[0] ||
                p[5]->src[0] != p[4] || p[6]->src[1] != p[5] || p[7]->view_src != p[0] || p[8]->src[0] != p[7] ||
                p[9]->src[0] != p[6] || p[9]->src[1] != p[8] || p[10]->src[0] != p[0]->src[0] ||
                p[11]->src[0] != p[10] || p[12]->view_src != p[2] || p[13]->src[0] != p[12] || p[14]->src[1] != p[11] ||
                p[14]->src[2] != p[13] || ggml_metal_expert_width(p[11]) != 1 || ggml_metal_expert_width(p[13]) != 1 ||
                p[11]->src[1] || p[13]->src[1]) {
                continue;
            }
            // Keep the down projection, scalar gate and multiply together.
            std::rotate(p + 4, p + 10, p + 12);
            std::rotate(p + 8, p + 12, p + 14);
            i += 13;
        }
    }

    // fuse nodes:
    // we don't want to make reorders that break fusing, so we first pack all fusable tensors
    //   and perform the reorder over the fused nodes. after the reorder is done, we unfuse
    for (int i = 0; i < n; i++) {
        node_info node = {
            /*.node =*/ gf->nodes[i],
            /*.fused =*/ {},
        };

        if (node.op() == GGML_OP_MUL_MAT_ID && i + 2 < n) {
            const ggml_op pattern[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
            const int indices[] = { i, i + 1, i + 2 };
            if (ggml_metal_is_gate_up(node.node, gf->nodes[i + 1], gf->nodes[i + 2]) &&
                ggml_can_fuse_subgraph_ext(gf, indices, 3, pattern, indices + 2, 1)) {
                node.add_fused(gf->nodes[++i]);
                node.add_fused(gf->nodes[++i]);
                nodes.push_back(std::move(node));
                continue;
            }
        }

        if (node.op() == GGML_OP_PAD && i + 4 < n) {
            const ggml_op pattern[] = { GGML_OP_PAD, GGML_OP_GATED_DELTA_NET, GGML_OP_VIEW, GGML_OP_VIEW,
                                        GGML_OP_SET_ROWS };
            const int     indices[] = { i, i + 1, i + 2, i + 3, i + 4 };
            const int     outputs[] = { i + 2, i + 4 };
            if (gf->nodes[i + 1]->src[5] == node.node &&
                ggml_can_fuse_subgraph_ext(gf, indices, 5, pattern, outputs, 2)) {
                // Keep both live outputs visible to the reorder pass.
                node.other_output = gf->nodes[i + 1];
                for (int k = 1; k < 5; ++k) {
                    node.add_fused(gf->nodes[++i]);
                }
                nodes.push_back(std::move(node));
                continue;
            }
        }

        if (ggml_metal_is_moe_sum(node.node) && i + 2 < n && gf->nodes[i + 1]->src[0] == node.node &&
            gf->nodes[i + 2]->src[0] == gf->nodes[i + 1]) {
            const ggml_op ops[]     = { GGML_OP_CUSTOM, GGML_OP_ADD, GGML_OP_ADD };
            const int     indices[] = { i, i + 1, i + 2 };
            if (ggml_can_fuse_subgraph_ext(gf, indices, 3, ops, indices + 2, 1)) {
                node.add_fused(gf->nodes[++i]);
                node.add_fused(gf->nodes[++i]);
                // Keep the next layer's normalization beside the expert sum.
                // The unnormalized residual remains live across attention.
                const ggml_op pair[] = {GGML_OP_RMS_NORM, GGML_OP_MUL};
                if ((ggml_metal_clover_active() || node.dst()->ne[1] >= 128) && i + 2 < n && gf->nodes[i + 1]->src[0] == node.dst() &&
                    gf->nodes[i + 2]->src[0] == gf->nodes[i + 1] && ggml_can_fuse(gf, i + 1, pair, 2)) {
                    node.other_output = node.dst();
                    node.add_fused(gf->nodes[++i]);
                    node.add_fused(gf->nodes[++i]);
                }
                nodes.push_back(std::move(node));
                continue;
            }
        }

        if (ggml_metal_can_fuse_conv_history_copy(gf, i)) {
            node.other_output = node.node;
            for (int j = 1; j <= 3; ++j) {
                node.add_fused(gf->nodes[++i]);
            }
            nodes.push_back(std::move(node));
            continue;
        }

        // fuse only ops that start with these operations
        // can be expanded when needed
        if (node.op() == GGML_OP_ADD ||
            node.op() == GGML_OP_NORM ||
            node.op() == GGML_OP_RMS_NORM) {
            ops[0] = node.op();

            int f = i + 1;
            while (f < n && f < i + MAX_FUSE) {
                // conservatively allow fusing only these ops
                // can be expanded when needed
                if (gf->nodes[f]->op != GGML_OP_ADD &&
                    gf->nodes[f]->op != GGML_OP_MUL &&
                    gf->nodes[f]->op != GGML_OP_NORM &&
                    gf->nodes[f]->op != GGML_OP_RMS_NORM) {
                    break;
                }
                ops[f - i] = gf->nodes[f]->op;
                f++;
            }

            f -= i;
            for (; f > 1; f--) {
                if (ggml_can_fuse(gf, i, ops, f)) {
                    break;
                }
            }

            // add the fused tensors into the node info so we can unfuse them later
            for (int k = 1; k < f; k++) {
                ++i;

                // the .dst() becomes the last fused tensor
                node.add_fused(gf->nodes[i]);
            }
        }

        nodes.push_back(std::move(node));
    }

#if 1
    // reorder to improve concurrency
    const auto order = ggml_metal_graph_optimize_reorder(nodes);
#else
    std::vector<int> order(nodes.size());
    for (size_t i = 0; i < nodes.size(); i++) {
        order[i] = i;
    }
#endif

    // unfuse
    {
        int j = 0;
        for (const auto i : order) {
            const auto & node = nodes[i];

            gf->nodes[j++] = node.node;

            for (auto * fused : node.fused) {
                gf->nodes[j++] = fused;
            }
        }
    }
}
