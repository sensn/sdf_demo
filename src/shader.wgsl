@group(0) @binding(0) var<storage, read> cubecl_output: array<u32>;

struct Resolution {
    width: u32,
    height: u32,
}
@group(0) @binding(1) var<uniform> res: Resolution;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var out: VertexOutput;
    
    let x = f32(i32(vertex_index & 1u) * 4 - 1);
    let y = f32(i32((vertex_index >> 1u) & 1u) * 4 - 1);
    
    out.position = vec4f(x, y, 0.0, 1.0);
    out.uv = vec2f(x * 0.5 + 0.5, 1.0 - (y * 0.5 + 0.5));
    return out;
}

// Helper: reads a single f16 element at `elem_idx` from a packed u32 storage buffer
fn read_f16(elem_idx: u32) -> f32 {
    let word = cubecl_output[elem_idx >> 1u];
    let pair = unpack2x16float(word);
    return select(pair.x, pair.y, (elem_idx & 1u) == 1u);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let pixel_x = u32(in.uv.x * f32(res.width));
    let pixel_y = u32(in.uv.y * f32(res.height));
    
    let base_index = (pixel_y * res.width + pixel_x) * 3u;

    let r = read_f16(base_index);
    let g = read_f16(base_index + 1u);
    let b = read_f16(base_index + 2u);
    
    return vec4f(r, g, b, 1.0);
}
