//! Pure-Rust CUDA Tile IR kernel builders modeled on `NVIDIA/cuda-rust` `cutile-kernels`.
//!
//! Includes portable FP32 vector/normalization/KVBM kernels (`sm_86`, `sm_89`, `sm_120`)
//! and a Blackwell `sm_120` NVFP4 (`F4E2M1FN`) block-scaled MMA capability-validated kernel.

use cutile_ir::builder::{append_op, build_single_block_region, OpBuilder};
use cutile_ir::bytecode::Opcode;
use cutile_ir::ir::*;

fn scalar_ty(s: ScalarType) -> Type {
    Type::Tile(TileType {
        shape: vec![],
        element_type: TileElementType::Scalar(s),
    })
}

fn tile_ty(shape: &[i64], s: ScalarType) -> Type {
    Type::Tile(TileType {
        shape: shape.to_vec(),
        element_type: TileElementType::Scalar(s),
    })
}

fn ptr_scalar_ty(s: ScalarType) -> Type {
    Type::Tile(TileType {
        shape: vec![],
        element_type: TileElementType::Pointer(Box::new(PointerType { pointee: s })),
    })
}

fn ptr_tile_ty(shape: &[i64], s: ScalarType) -> Type {
    Type::Tile(TileType {
        shape: shape.to_vec(),
        element_type: TileElementType::Pointer(Box::new(PointerType { pointee: s })),
    })
}

fn make_entry_module(
    name: &str,
    args: &[Type],
    hints: Option<OptimizationHints>,
    body: impl FnOnce(&mut Module, BlockId, &[Value]),
) -> Module {
    let mut module = Module::new(name);
    let (region, block, values) = build_single_block_region(&mut module, args);
    body(&mut module, block, &values);
    let (ret, _) = OpBuilder::new(Opcode::Return, Location::Unknown).build(&mut module);
    append_op(&mut module, block, ret);
    let mut eb = OpBuilder::new(Opcode::Entry, Location::Unknown)
        .attr("sym_name", Attribute::String(name.to_string()))
        .attr(
            "function_type",
            Attribute::Type(Type::Func(FuncType {
                inputs: args.to_vec(),
                results: vec![],
            })),
        )
        .region(region);
    if let Some(h) = hints {
        eb = eb.attr("optimization_hints", Attribute::OptimizationHints(h));
    }
    let (entry, _) = eb.build(&mut module);
    module.functions.push(entry);
    module
}

fn build_f32_const_tile(m: &mut Module, b: BlockId, shape: &[i64], val: f32) -> Value {
    let ty = tile_ty(shape, ScalarType::F32);
    let (op, res) = OpBuilder::new(Opcode::Constant, Location::Unknown)
        .result(ty.clone())
        .attr(
            "value",
            Attribute::DenseElements(DenseElements {
                element_type: ty,
                shape: vec![],
                data: val.to_le_bytes().to_vec(),
            }),
        )
        .build(m);
    append_op(m, b, op);
    res[0]
}

fn build_i32_const_tile(m: &mut Module, b: BlockId, shape: &[i64], val: i32) -> Value {
    let ty = tile_ty(shape, ScalarType::I32);
    let (op, res) = OpBuilder::new(Opcode::Constant, Location::Unknown)
        .result(ty.clone())
        .attr(
            "value",
            Attribute::DenseElements(DenseElements {
                element_type: ty,
                shape: vec![],
                data: val.to_le_bytes().to_vec(),
            }),
        )
        .build(m);
    append_op(m, b, op);
    res[0]
}

fn build_offset_ptrs(
    m: &mut Module,
    b: BlockId,
    base_ptr: Value,
    tile_idx: Value,
    tile_len: i64,
    elem: ScalarType,
) -> Value {
    let shape = [tile_len];
    let (i_op, i_res) = OpBuilder::new(Opcode::Iota, Location::Unknown)
        .result(tile_ty(&shape, ScalarType::I32))
        .build(m);
    append_op(m, b, i_op);

    let tile_len_c = build_i32_const_tile(m, b, &[], tile_len as i32);
    let (mul_op, mul_res) = OpBuilder::new(Opcode::MulI, Location::Unknown)
        .operand(tile_idx)
        .operand(tile_len_c)
        .result(scalar_ty(ScalarType::I32))
        .build(m);
    append_op(m, b, mul_op);

    let (rb_op, rb_res) = OpBuilder::new(Opcode::Reshape, Location::Unknown)
        .operand(mul_res[0])
        .result(tile_ty(&[1], ScalarType::I32))
        .build(m);
    append_op(m, b, rb_op);

    let (bb_op, bb_res) = OpBuilder::new(Opcode::Broadcast, Location::Unknown)
        .operand(rb_res[0])
        .result(tile_ty(&shape, ScalarType::I32))
        .build(m);
    append_op(m, b, bb_op);

    let (idx_op, idx_res) = OpBuilder::new(Opcode::AddI, Location::Unknown)
        .operand(bb_res[0])
        .operand(i_res[0])
        .result(tile_ty(&shape, ScalarType::I32))
        .build(m);
    append_op(m, b, idx_op);

    let (pr_op, pr_res) = OpBuilder::new(Opcode::Reshape, Location::Unknown)
        .operand(base_ptr)
        .result(ptr_tile_ty(&[1], elem))
        .build(m);
    append_op(m, b, pr_op);

    let (pb_op, pb_res) = OpBuilder::new(Opcode::Broadcast, Location::Unknown)
        .operand(pr_res[0])
        .result(ptr_tile_ty(&shape, elem))
        .build(m);
    append_op(m, b, pb_op);

    let (off_op, off_res) = OpBuilder::new(Opcode::Offset, Location::Unknown)
        .operand(pb_res[0])
        .operand(idx_res[0])
        .result(ptr_tile_ty(&shape, elem))
        .build(m);
    append_op(m, b, off_op);
    off_res[0]
}

fn build_load_f32_tile(m: &mut Module, b: BlockId, ptrs: Value, tile_len: i64) -> (Value, Value) {
    let (op, res) = OpBuilder::new(Opcode::LoadPtrTko, Location::Unknown)
        .operand(ptrs)
        .result(tile_ty(&[tile_len], ScalarType::F32))
        .result(Type::Token)
        .attr("memory_ordering_semantics", Attribute::i32(0))
        .attr(
            "operandSegmentSizes",
            Attribute::Array(vec![
                Attribute::i32(1),
                Attribute::i32(0),
                Attribute::i32(0),
                Attribute::i32(0),
            ]),
        )
        .build(m);
    append_op(m, b, op);
    (res[0], res[1])
}

fn build_store_f32_tile(m: &mut Module, b: BlockId, ptrs: Value, vals: Value, tok: Value) -> Value {
    let (op, res) = OpBuilder::new(Opcode::StorePtrTko, Location::Unknown)
        .operand(ptrs)
        .operand(vals)
        .operand(tok)
        .result(Type::Token)
        .attr("memory_ordering_semantics", Attribute::i32(0))
        .attr(
            "operandSegmentSizes",
            Attribute::Array(vec![
                Attribute::i32(1),
                Attribute::i32(1),
                Attribute::i32(0),
                Attribute::i32(1),
            ]),
        )
        .build(m);
    append_op(m, b, op);
    res[0]
}

fn standard_hints(arch: &str, num_cta_in_cga: Option<i64>) -> OptimizationHints {
    let mut entries = vec![("occupancy".into(), Attribute::i32(1))];
    if let Some(cga) = num_cta_in_cga {
        entries.push(("num_cta_in_cga".into(), Attribute::i32(cga)));
    }
    OptimizationHints {
        entries: vec![(arch.into(), entries)],
    }
}

/// 1. Elementwise FP32 vector add (`out = a + b`, 128 elements per tile block).
pub fn tile_add_f32(arch: &str) -> Module {
    const TILE: i64 = 128;
    let p_f32 = ptr_scalar_ty(ScalarType::F32);
    make_entry_module(
        "tile_add_f32",
        &[p_f32.clone(), p_f32.clone(), p_f32],
        Some(standard_hints(arch, None)),
        |m, b, args| {
            let (bid_op, bid_res) = OpBuilder::new(Opcode::GetTileBlockId, Location::Unknown)
                .result(scalar_ty(ScalarType::I32))
                .result(scalar_ty(ScalarType::I32))
                .result(scalar_ty(ScalarType::I32))
                .build(m);
            append_op(m, b, bid_op);
            let pa = build_offset_ptrs(m, b, args[0], bid_res[0], TILE, ScalarType::F32);
            let pb = build_offset_ptrs(m, b, args[1], bid_res[0], TILE, ScalarType::F32);
            let po = build_offset_ptrs(m, b, args[2], bid_res[0], TILE, ScalarType::F32);
            let (va, ta) = build_load_f32_tile(m, b, pa, TILE);
            let (vb, tb) = build_load_f32_tile(m, b, pb, TILE);
            let (add_op, add_res) = OpBuilder::new(Opcode::AddF, Location::Unknown)
                .operand(va)
                .operand(vb)
                .result(tile_ty(&[TILE], ScalarType::F32))
                .attr("rounding_mode", Attribute::i32(0))
                .build(m);
            append_op(m, b, add_op);
            let (jt_op, jt_res) = OpBuilder::new(Opcode::JoinTokens, Location::Unknown)
                .operand(ta)
                .operand(tb)
                .result(Type::Token)
                .build(m);
            append_op(m, b, jt_op);
            let _ = build_store_f32_tile(m, b, po, add_res[0], jt_res[0]);
        },
    )
}

/// 2. SAXPY / residual blend (`out = alpha * a + b`, 128 elements per tile block).
pub fn tile_scale_add_f32(arch: &str) -> Module {
    const TILE: i64 = 128;
    let p_f32 = ptr_scalar_ty(ScalarType::F32);
    make_entry_module(
        "tile_scale_add_f32",
        &[p_f32.clone(), p_f32.clone(), p_f32, scalar_ty(ScalarType::F32)],
        Some(standard_hints(arch, None)),
        |m, b, args| {
            let (bid_op, bid_res) = OpBuilder::new(Opcode::GetTileBlockId, Location::Unknown)
                .result(scalar_ty(ScalarType::I32))
                .result(scalar_ty(ScalarType::I32))
                .result(scalar_ty(ScalarType::I32))
                .build(m);
            append_op(m, b, bid_op);
            let pa = build_offset_ptrs(m, b, args[0], bid_res[0], TILE, ScalarType::F32);
            let pb = build_offset_ptrs(m, b, args[1], bid_res[0], TILE, ScalarType::F32);
            let po = build_offset_ptrs(m, b, args[2], bid_res[0], TILE, ScalarType::F32);
            let (va, ta) = build_load_f32_tile(m, b, pa, TILE);
            let (vb, tb) = build_load_f32_tile(m, b, pb, TILE);

            let (ar_op, ar_res) = OpBuilder::new(Opcode::Reshape, Location::Unknown)
                .operand(args[3])
                .result(tile_ty(&[1], ScalarType::F32))
                .build(m);
            append_op(m, b, ar_op);
            let (ab_op, ab_res) = OpBuilder::new(Opcode::Broadcast, Location::Unknown)
                .operand(ar_res[0])
                .result(tile_ty(&[TILE], ScalarType::F32))
                .build(m);
            append_op(m, b, ab_op);

            let (fma_op, fma_res) = OpBuilder::new(Opcode::Fma, Location::Unknown)
                .operand(va)
                .operand(ab_res[0])
                .operand(vb)
                .result(tile_ty(&[TILE], ScalarType::F32))
                .attr("rounding_mode", Attribute::i32(0))
                .build(m);
            append_op(m, b, fma_op);
            let (jt_op, jt_res) = OpBuilder::new(Opcode::JoinTokens, Location::Unknown)
                .operand(ta)
                .operand(tb)
                .result(Type::Token)
                .build(m);
            append_op(m, b, jt_op);
            let _ = build_store_f32_tile(m, b, po, fma_res[0], jt_res[0]);
        },
    )
}

/// 3. Rowwise FP32 RMSNorm (128-element row per tile block, modeled on `norms_decode.rs`).
pub fn tile_rmsnorm_row_f32(arch: &str) -> Module {
    const ROW: i64 = 128;
    let p_f32 = ptr_scalar_ty(ScalarType::F32);
    make_entry_module(
        "tile_rmsnorm_row_f32",
        &[p_f32.clone(), p_f32.clone(), p_f32, scalar_ty(ScalarType::F32)],
        Some(standard_hints(arch, None)),
        |m, b, args| {
            let (bid_op, bid_res) = OpBuilder::new(Opcode::GetTileBlockId, Location::Unknown)
                .result(scalar_ty(ScalarType::I32))
                .result(scalar_ty(ScalarType::I32))
                .result(scalar_ty(ScalarType::I32))
                .build(m);
            append_op(m, b, bid_op);
            let px = build_offset_ptrs(m, b, args[0], bid_res[0], ROW, ScalarType::F32);
            let zero_idx = build_i32_const_tile(m, b, &[], 0);
            let pw = build_offset_ptrs(m, b, args[1], zero_idx, ROW, ScalarType::F32);
            let po = build_offset_ptrs(m, b, args[2], bid_res[0], ROW, ScalarType::F32);
            let (vx, tx) = build_load_f32_tile(m, b, px, ROW);
            let (vw, tw) = build_load_f32_tile(m, b, pw, ROW);

            let (sq_op, sq_res) = OpBuilder::new(Opcode::MulF, Location::Unknown)
                .operand(vx)
                .operand(vx)
                .result(tile_ty(&[ROW], ScalarType::F32))
                .attr("rounding_mode", Attribute::i32(0))
                .build(m);
            append_op(m, b, sq_op);

            let (r_reg, r_blk, r_args) =
                build_single_block_region(m, &[scalar_ty(ScalarType::F32), scalar_ty(ScalarType::F32)]);
            let (r_add, r_add_res) = OpBuilder::new(Opcode::AddF, Location::Unknown)
                .operand(r_args[0])
                .operand(r_args[1])
                .result(scalar_ty(ScalarType::F32))
                .attr("rounding_mode", Attribute::i32(0))
                .build(m);
            append_op(m, r_blk, r_add);
            let (r_y, _) = OpBuilder::new(Opcode::Yield, Location::Unknown)
                .operand(r_add_res[0])
                .build(m);
            append_op(m, r_blk, r_y);
            let (red_op, red_res) = OpBuilder::new(Opcode::Reduce, Location::Unknown)
                .operand(sq_res[0])
                .result(scalar_ty(ScalarType::F32))
                .attr("dim", Attribute::i32(0))
                .attr(
                    "identities",
                    Attribute::Array(vec![Attribute::Float(0.0, Type::Scalar(ScalarType::F32))]),
                )
                .region(r_reg)
                .build(m);
            append_op(m, b, red_op);

            let inv_n = build_f32_const_tile(m, b, &[], 1.0f32 / (ROW as f32));
            let (mean_op, mean_res) = OpBuilder::new(Opcode::MulF, Location::Unknown)
                .operand(red_res[0])
                .operand(inv_n)
                .result(scalar_ty(ScalarType::F32))
                .attr("rounding_mode", Attribute::i32(0))
                .build(m);
            append_op(m, b, mean_op);

            let (var_op, var_res) = OpBuilder::new(Opcode::AddF, Location::Unknown)
                .operand(mean_res[0])
                .operand(args[3])
                .result(scalar_ty(ScalarType::F32))
                .attr("rounding_mode", Attribute::i32(0))
                .build(m);
            append_op(m, b, var_op);

            let (rsq_op, rsq_res) = OpBuilder::new(Opcode::Rsqrt, Location::Unknown)
                .operand(var_res[0])
                .result(scalar_ty(ScalarType::F32))
                .build(m);
            append_op(m, b, rsq_op);

            let (rr_op, rr_res) = OpBuilder::new(Opcode::Reshape, Location::Unknown)
                .operand(rsq_res[0])
                .result(tile_ty(&[1], ScalarType::F32))
                .build(m);
            append_op(m, b, rr_op);
            let (rb_op, rb_res) = OpBuilder::new(Opcode::Broadcast, Location::Unknown)
                .operand(rr_res[0])
                .result(tile_ty(&[ROW], ScalarType::F32))
                .build(m);
            append_op(m, b, rb_op);

            let (nx_op, nx_res) = OpBuilder::new(Opcode::MulF, Location::Unknown)
                .operand(vx)
                .operand(rb_res[0])
                .result(tile_ty(&[ROW], ScalarType::F32))
                .attr("rounding_mode", Attribute::i32(0))
                .build(m);
            append_op(m, b, nx_op);
            let (out_op, out_res) = OpBuilder::new(Opcode::MulF, Location::Unknown)
                .operand(nx_res[0])
                .operand(vw)
                .result(tile_ty(&[ROW], ScalarType::F32))
                .attr("rounding_mode", Attribute::i32(0))
                .build(m);
            append_op(m, b, out_op);

            let (jt_op, jt_res) = OpBuilder::new(Opcode::JoinTokens, Location::Unknown)
                .operand(tx)
                .operand(tw)
                .result(Type::Token)
                .build(m);
            append_op(m, b, jt_op);
            let _ = build_store_f32_tile(m, b, po, out_res[0], jt_res[0]);
        },
    )
}

/// 4. Tiled KVBM block copy (uses `num_cta_in_cga=2` hint on Blackwell `sm_120`).
pub fn tile_kvbm_copy_f32(arch: &str) -> Module {
    const TILE: i64 = 128;
    let cga = arch.starts_with("sm_120").then_some(2);
    let p_f32 = ptr_scalar_ty(ScalarType::F32);
    make_entry_module(
        "tile_kvbm_copy_f32",
        &[p_f32.clone(), p_f32],
        Some(standard_hints(arch, cga)),
        |m, b, args| {
            let (bid_op, bid_res) = OpBuilder::new(Opcode::GetTileBlockId, Location::Unknown)
                .result(scalar_ty(ScalarType::I32))
                .result(scalar_ty(ScalarType::I32))
                .result(scalar_ty(ScalarType::I32))
                .build(m);
            append_op(m, b, bid_op);
            let ps = build_offset_ptrs(m, b, args[0], bid_res[0], TILE, ScalarType::F32);
            let pd = build_offset_ptrs(m, b, args[1], bid_res[0], TILE, ScalarType::F32);
            let (vs, ts) = build_load_f32_tile(m, b, ps, TILE);
            let _ = build_store_f32_tile(m, b, pd, vs, ts);
        },
    )
}

fn build_raw_const_tile(m: &mut Module, b: BlockId, shape: &[i64], s: ScalarType, byte: u8) -> Value {
    let ty = tile_ty(shape, s);
    let (op, res) = OpBuilder::new(Opcode::Constant, Location::Unknown)
        .result(ty.clone())
        .attr(
            "value",
            Attribute::DenseElements(DenseElements {
                element_type: ty,
                shape: vec![],
                data: vec![byte],
            }),
        )
        .build(m);
    append_op(m, b, op);
    res[0]
}

/// 5. Blackwell `sm_120` Tile IR 13.4 NVFP4 (`F4E2M1FN`) block-scaled MMA capability module.
///
/// Uses `F4E2M1FN` operands + `F8E8M0FNU` block scales into `MmaFScaled`, then flattens
/// and stores the `[16, 16]` FP32 accumulator so `tileiras` emits real SM120 block-scaled MMA code.
pub fn tile_nvfp4_capability_ir() -> Module {
    let p_f32 = ptr_scalar_ty(ScalarType::F32);
    let ty_acc = tile_ty(&[16, 16], ScalarType::F32);
    make_entry_module(
        "tile_nvfp4_capability_ir",
        &[p_f32],
        Some(standard_hints("sm_120", None)),
        |m, b, args| {
            let lhs = build_raw_const_tile(m, b, &[16, 32], ScalarType::F4E2M1FN, 0x02);
            let rhs = build_raw_const_tile(m, b, &[32, 16], ScalarType::F4E2M1FN, 0x02);
            let acc = build_f32_const_tile(m, b, &[16, 16], 0.0);
            let lhs_sc = build_raw_const_tile(m, b, &[16, 1], ScalarType::F8E8M0FNU, 0x7f);
            let rhs_sc = build_raw_const_tile(m, b, &[1, 16], ScalarType::F8E8M0FNU, 0x7f);
            let (mma_op, mma_res) = OpBuilder::new(Opcode::MmaFScaled, Location::Unknown)
                .operand(lhs)
                .operand(rhs)
                .operand(acc)
                .operand(lhs_sc)
                .operand(rhs_sc)
                .result(ty_acc)
                .build(m);
            append_op(m, b, mma_op);
            let (flat_op, flat_res) = OpBuilder::new(Opcode::Reshape, Location::Unknown)
                .operand(mma_res[0])
                .result(tile_ty(&[256], ScalarType::F32))
                .build(m);
            append_op(m, b, flat_op);
            let zero_idx = build_i32_const_tile(m, b, &[], 0);
            let po = build_offset_ptrs(m, b, args[0], zero_idx, 256, ScalarType::F32);
            let (tok_op, tok_res) = OpBuilder::new(Opcode::MakeToken, Location::Unknown)
                .result(Type::Token)
                .build(m);
            append_op(m, b, tok_op);
            let _ = build_store_f32_tile(m, b, po, flat_res[0], tok_res[0]);
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::TileIrCompiler;

    #[test]
    fn multi_arch_compile_and_cache_hit() {
        let compiler = TileIrCompiler::discover().expect("CUDA 13.4 tileiras must be installed");
        let ver = compiler.default_version;
        for arch in ["sm_86", "sm_89", "sm_120"] {
            let m_add = tile_add_f32(arch);
            let c1 = compiler
                .compile_module(&m_add, arch, ver)
                .unwrap_or_else(|e| panic!("tile_add_f32 {arch}: {e}"));
            assert!(!c1.cubin.is_empty(), "empty cubin for tile_add_f32 {arch}");
            let c2 = compiler
                .compile_module(&m_add, arch, ver)
                .expect("second compile should hit cache");
            assert!(c2.cache_hit, "expected disk cache hit for tile_add_f32 {arch}");

            let m_sax = tile_scale_add_f32(arch);
            let cs = compiler
                .compile_module(&m_sax, arch, ver)
                .unwrap_or_else(|e| panic!("tile_scale_add_f32 {arch}: {e}"));
            assert!(!cs.cubin.is_empty());

            let m_rms = tile_rmsnorm_row_f32(arch);
            let cr = compiler
                .compile_module(&m_rms, arch, ver)
                .unwrap_or_else(|e| panic!("tile_rmsnorm_row_f32 {arch}: {e}"));
            assert!(!cr.cubin.is_empty());

            let m_kv = tile_kvbm_copy_f32(arch);
            let ck = compiler
                .compile_module(&m_kv, arch, ver)
                .unwrap_or_else(|e| panic!("tile_kvbm_copy_f32 {arch}: {e}"));
            assert!(!ck.cubin.is_empty());
            println!(
                "  [aiko-cutile] {arch} OK: add={}B saxpy={}B rmsnorm={}B kvbm={}B (v{})",
                c1.cubin.len(),
                cs.cubin.len(),
                cr.cubin.len(),
                ck.cubin.len(),
                c1.bytecode_version
            );
        }

        // Blackwell SM120 NVFP4 block-scaled MMA capability check + tileiras assembly.
        let m_fp4 = tile_nvfp4_capability_ir();
        let cf = compiler
            .compile_module(&m_fp4, "sm_120", ver)
            .expect("tile_nvfp4_capability_ir sm_120 assemble");
        assert!(!cf.cubin.is_empty());
        println!(
            "  [aiko-cutile] sm_120 NVFP4 MmaFScaled OK: {}B (v{})",
            cf.cubin.len(),
            cf.bytecode_version
        );
    }
}
