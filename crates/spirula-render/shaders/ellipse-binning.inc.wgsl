fn ellipse_support(cov: vec3<f32>, opacity: f32, cutoff: f32) -> vec4<f32> {
 let product = cov.x * cov.z;
 let determinant = product - cov.y * cov.y;
 if cov.x <= 0.0 || cov.z <= 0.0 || !finite(determinant) || determinant <= 0.01 * product {
  return vec4<f32>(0.0);
 }
 let energy = 2.0 * log(opacity / cutoff) + 0.02;
 let y_radius = sqrt(energy * cov.z);
 let x_extremum_y = cov.y * sqrt(energy / cov.x);
 let half_width = sqrt(determinant / product) * sqrt(energy * cov.x);
 let slope = cov.y / cov.z;
 if !(y_radius > 0.0) || !finite(y_radius) || !finite(x_extremum_y) || !finite(half_width) || !finite(slope) {
  return vec4<f32>(0.0);
 }
 return vec4<f32>(slope, half_width, x_extremum_y, y_radius);
}

fn ellipse_columns(ellipse: vec4<f32>, mean: vec2<f32>, row_index: u32, columns: vec2<u32>, edge: f32) -> vec2<u32> {
 let bottom = f32(row_index) * edge - mean.y;
 let top = bottom + edge;
 if bottom > ellipse.w || top < -ellipse.w { return vec2<u32>(columns.x); }
 let lower = clamp(bottom, -ellipse.w, ellipse.w);
 let upper = clamp(top, -ellipse.w, ellipse.w);
 let extremum_y = clamp(vec2<f32>(-ellipse.z, ellipse.z), vec2<f32>(lower), vec2<f32>(upper));
 let norm = extremum_y / ellipse.w;
 let half_width = ellipse.y * sqrt(max(vec2<f32>(0.0), 1.0 - norm * norm));
 let bounds = mean.x + ellipse.x * extremum_y + vec2<f32>(-half_width.x, half_width.y);
 if !finite(bounds.x) || !finite(bounds.y) { return columns; }
 let first = u32(clamp(floor((bounds.x - 0.01) / edge), f32(columns.x), f32(columns.y)));
 let end = u32(clamp(ceil((bounds.y + 0.01) / edge), f32(first), f32(columns.y)));
 return vec2<u32>(first, end);
}
