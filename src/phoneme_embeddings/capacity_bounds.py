"""Oracle affine output-subspace lower bounds for shared residual predictors."""
import numpy as np


def grouped_mse_floor(targets,groups,weights=None):
    """Minimum empirical MSE of any deterministic function of exact input groups.

    This finite-sample lookup oracle is not a population noise-floor estimate.
    """
    targets=np.asarray(targets,dtype=np.float64);groups=np.asarray(groups,dtype=np.int64)
    if targets.ndim!=2 or not len(targets) or targets.shape[1]<1 or not np.isfinite(targets).all():raise ValueError('Finite nonempty target matrix required')
    if groups.shape!=(len(targets),) or (groups<0).any():raise ValueError('Nonnegative group ID per target required')
    weights=np.ones(len(targets)) if weights is None else np.asarray(weights,dtype=np.float64)
    if weights.shape!=(len(targets),) or not np.isfinite(weights).all() or (weights<=0).any():raise ValueError('Finite positive weights required')
    _,dense=np.unique(groups,return_inverse=True)
    mass=np.bincount(dense,weights=weights)
    sums=np.zeros((len(mass),targets.shape[1]));np.add.at(sums,dense,targets*weights[:,None])
    means=sums/mass[:,None]
    squared=(targets-means[dense])**2
    risk=float(np.sum(squared*weights[:,None])/(weights.sum()*targets.shape[1]))
    residual=np.bincount(dense,weights=squared.mean(axis=1)*weights)
    return {'empirical_lookup_mse_floor':risk,'input_groups':len(mass),
        'groups_with_nonzero_target_variance':int(np.sum(residual>1e-14)),
        'effective_weight_sum':float(weights.sum())}


def displacement_bounds(deltas,widths):
    deltas=np.asarray(deltas,dtype=np.float64)
    if deltas.ndim!=2 or not len(deltas) or not np.isfinite(deltas).all():raise ValueError('Finite nonempty matrix required')
    if any(int(w)!=w or w<0 for w in widths):raise ValueError('Widths must be nonnegative integers')
    centered=deltas-deltas.mean(axis=0,keepdims=True)
    squared=np.linalg.svd(centered,compute_uv=False)**2
    denominator=deltas.shape[0]*deltas.shape[1]
    return [{'width':int(w),'oracle_mse_lower_bound':float(squared[int(w):].sum()/denominator),
             'scope':'Affine rank-width reconstruction of observed displacements; oracle diagnostic, not a trained predictor.'} for w in widths]
