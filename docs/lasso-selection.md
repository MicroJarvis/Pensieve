# Lasso selection

Lasso selection uses one polygon fill rule in the viewport reference and the
GPU pass. The rule is even-odd with an inclusive boundary. For each nonzero
edge, a horizontal ray from the query point toggles membership when it crosses
the edge using a half-open Y interval. A point on an edge, including a vertex,
is inside. Horizontal edges do not toggle the result. Repeated consecutive
vertices and a repeated first/last closure vertex are accepted.

The lasso polygon is stored in viewport-relative physical pixels. Logical UI
coordinates are retained in the replay record so fractional DPI and viewport
offsets can be reconstructed exactly. Vertices outside the viewport remain in
the polygon, while projected point centers are filtered by the camera image,
visibility masks, evaluated visibility, and near/far clipping before the GPU
polygon pass.

Through mode writes every center contained by the polygon into the per-row
bitmap. VisibleOnly and Dominant use the existing sparse depth-stack
compositing path, so the lasso pass has no per-pixel slot limit or viewport-area
budget.
