"""Oracle affine output-subspace lower bounds for shared residual predictors."""
import numpy as np


def displacement_bounds(deltas,widths):
    deltas=np.asarray(deltas,dtype=np.float64)
    if deltas.ndim!=2 or not len(deltas) or not np.isfinite(deltas).all():raise ValueError('Finite nonempty matrix required')
    if any(int(w)!=w or w<0 for w in widths):raise ValueError('Widths must be nonnegative integers')
    centered=deltas-deltas.mean(axis=0,keepdims=True)
    squared=np.linalg.svd(centered,compute_uv=False)**2
    denominator=deltas.shape[0]*deltas.shape[1]
    return [{'width':int(w),'oracle_mse_lower_bound':float(squared[int(w):].sum()/denominator),
             'scope':'Affine rank-width reconstruction of observed displacements; oracle diagnostic, not a trained predictor.'} for w in widths]
