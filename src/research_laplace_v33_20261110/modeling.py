"""Identifiable multinomial weighted-SUM MAP and exact full-head Laplace."""
import time
import numpy as np
from scipy.linalg import cho_solve,solve_triangular
from scipy.special import logsumexp,softmax,xlogy


class NumericalFailure(ArithmeticError):
    def __init__(self,reason,trace):super().__init__(reason);self.trace=trace


def reference_theta(coef,intercept):
    coef,intercept=np.asarray(coef,np.float64),np.asarray(intercept,np.float64)
    if coef.ndim!=2 or coef.shape[0]!=5 or intercept.shape!=(5,):raise ValueError('Five-class source head required')
    return np.column_stack((coef[1:]-coef[0],intercept[1:]-intercept[0]))


def design(x):
    x=np.asarray(x,np.float64)
    if x.ndim!=2 or not x.shape[0] or not np.isfinite(x).all():raise ValueError('Finite nonempty hidden matrix required')
    return np.column_stack((x,np.ones(len(x))))


def prior_matrix(q,C):
    if q<2 or not np.isfinite(C) or C<=0:raise ValueError('Positive C and at least one slope required')
    R=np.eye(4)-np.ones((4,4))/5
    return np.kron(R,np.diag([1.]*(q-1)+[0.]))/C


def objective(theta,z,y,w,C,*,hessian=True):
    """SUM_i w_i CE_i + .5/C Σ_slope delta.T R delta; flat intercept.

    No division by N or sum(w), no clipped log probabilities. The reference
    logits are zero. Flattening is class-major: four consecutive q-vectors.
    """
    theta,z,y,w=np.asarray(theta,np.float64),np.asarray(z,np.float64),np.asarray(y),np.asarray(w,np.float64)
    q=z.shape[1]
    if (theta.shape!=(4,q) or y.shape!=(len(z),) or y.dtype.kind not in 'iu' or (y<0).any() or (y>=5).any() or
        w.shape!=y.shape or not np.isfinite(w).all() or (w<=0).any() or not np.isfinite(theta).all() or not np.isfinite(z).all()):
        raise ValueError('Finite aligned multinomial objective inputs required')
    logits=np.column_stack((np.zeros(len(z)),z@theta.T));lp=logits-logsumexp(logits,axis=1,keepdims=True)
    p=np.exp(lp);P=prior_matrix(q,C);flat=theta.ravel()
    loss=float(-np.dot(w,lp[np.arange(len(y)),y])+.5*flat@P@flat)
    delta=p[:,1:].copy();nonref=y>0;delta[np.flatnonzero(nonref),y[nonref]-1]-=1
    gradient=((w[:,None]*delta).T@z).ravel()+P@flat
    H=None
    if hessian:
        H=P.copy()
        for j in range(4):
            for k in range(j,4):
                v=w*p[:,j+1]*((1. if j==k else 0.)-p[:,k+1])
                block=z.T@(z*v[:,None]);a=slice(j*q,(j+1)*q);b=slice(k*q,(k+1)*q)
                H[a,b]+=block
                if j!=k:H[b,a]+=block.T
    if not np.isfinite(loss) or not np.isfinite(gradient).all() or (H is not None and not np.isfinite(H).all()):
        raise ArithmeticError('Nonfinite objective derivatives')
    return loss,gradient,H


def factor(H,settings):
    H=np.asarray(H,np.float64)
    if H.ndim!=2 or not H.shape[0] or H.shape[0]!=H.shape[1] or not np.isfinite(H).all():
        raise ArithmeticError('Finite nonempty square precision required')
    norm=max(1.,float(np.linalg.norm(H,ord=np.inf)))
    asym=float(np.linalg.norm(H-H.T,ord=np.inf)/norm)
    if asym>settings['symmetry_relative_tolerance']:raise ArithmeticError('Precision symmetry gate failed')
    # No symmetrizing projection and no jitter: retain the exact computed H.
    L=np.linalg.cholesky(H)
    residual=float(np.linalg.norm(L@L.T-H,ord=np.inf)/norm)
    if not np.isfinite(L).all() or not np.isfinite(residual) or residual>settings['cholesky_relative_residual_tolerance']:raise ArithmeticError('Cholesky reconstruction gate failed')
    return L,{'relative_asymmetry_inf':asym,'relative_cholesky_residual_inf':residual}


def refine(initial,z,y,w,C,settings):
    theta=np.asarray(initial,np.float64).copy();trace=[];began=time.perf_counter()
    try:
        for step in range(settings['max_newton_steps']+1):
            loss,g,H=objective(theta,z,y,w,C);L,quality=factor(H,settings)
            direction=cho_solve((L,True),g,check_finite=False);decrement=float(g@direction)
            if not np.isfinite(decrement) or decrement<0:raise ArithmeticError('Invalid Newton decrement')
            item={'step':step,'objective':loss,'gradient_max_abs':float(np.max(np.abs(g))),
                'newton_decrement_squared':decrement,'newton_decrement_half':decrement/2,**quality}
            trace.append(item)
            if decrement/2<=settings['newton_decrement_half_tolerance']:
                covariance=cho_solve((L,True),np.eye(len(g)),check_finite=False)
                residual=float(np.linalg.norm(H@covariance-np.eye(len(g)),ord=np.inf))
                if not np.isfinite(covariance).all() or residual>settings['covariance_relative_residual_tolerance']:
                    raise ArithmeticError('Covariance inverse residual gate failed')
                item.update(converged_before_step=True,covariance_inverse_residual_inf=residual)
                return {'theta':theta,'precision':H,'precision_cholesky':L,'covariance':covariance,
                    'trace':trace,'accepted_steps':step,'objective':loss,'gradient_max_abs':item['gradient_max_abs'],
                    'covariance_inverse_residual_inf':residual,'seconds':time.perf_counter()-began}
            if step==settings['max_newton_steps']:raise ArithmeticError('Newton step budget exhausted without convergence')
            allowance=settings['armijo_roundoff_epsilon_multiplier']*np.finfo(np.float64).eps*max(1.,abs(loss))
            attempts=[];accepted=False
            for halvings in range(settings['max_halvings']+1):
                alpha=2.**(-halvings);candidate=theta-alpha*direction.reshape(theta.shape)
                if np.array_equal(candidate,theta):
                    attempts.append({'halvings':halvings,'alpha':alpha,'bitwise_zero_step':True});continue
                newloss=objective(candidate,z,y,w,C,hessian=False)[0]
                bound=loss-settings['armijo_c1']*alpha*decrement+allowance
                attempts.append({'halvings':halvings,'alpha':alpha,'objective':newloss,'armijo_bound':bound})
                if newloss<=bound:
                    theta=candidate;accepted=True;item.update(alpha=alpha,halvings=halvings,objective_after=newloss,
                        roundoff_allowance=allowance,step_l2=float(alpha*np.linalg.norm(direction)))
                    break
            item['line_search']=attempts
            if not accepted:raise ArithmeticError('Armijo search/stagnation failure')
    except (ArithmeticError,np.linalg.LinAlgError) as error:
        raise NumericalFailure(str(error),trace) from error
    raise NumericalFailure('Unreachable incomplete refinement',trace)


def samples(theta,L,Z):
    """H=L L.T, hence deviations L^-T Z; one bank shared by every request."""
    theta,L,Z=np.asarray(theta),np.asarray(L),np.asarray(Z)
    if Z.ndim!=2 or Z.shape[1]!=theta.size or L.shape!=(theta.size,theta.size):raise ValueError('Wrong posterior/bank dimensions')
    dev=solve_triangular(L.T,Z.T,lower=False,check_finite=True).T
    return (theta.ravel()[None,:]+dev).reshape(len(Z),*theta.shape)


def theta_probabilities(theta,z):
    return softmax(np.column_stack((np.zeros(len(z)),z@theta.T)),axis=1)


def entropy(p):return -np.sum(xlogy(p,p),axis=-1)


def predict(theta,L,x,primary_Z,secondary_Z,*,store_draws=False,chunk=512):
    if primary_Z.shape!=(256,theta.size) or (secondary_Z is not None and secondary_Z.shape!=(64,theta.size)):raise ValueError('Registered bank sizes required')
    began=time.perf_counter();z=design(x);bank=samples(theta,L,primary_Z)
    secondary=None if secondary_Z is None else samples(theta,L,secondary_Z)
    sampling_seconds=time.perf_counter()-began
    n=len(z);out={'map_raw_p':np.empty((n,5),np.float64)}
    for count in (16,64,256):
        out.update({f'mc{count}_raw_p':np.empty((n,5)),f'mc{count}_mi':np.empty(n),
            f'mc{count}_predictive_entropy':np.empty(n),f'mc{count}_expected_entropy':np.empty(n)})
    if secondary is not None:out.update(secondary64_raw_p=np.empty((n,5)),secondary64_mi=np.empty(n),
        secondary64_predictive_entropy=np.empty(n),secondary64_expected_entropy=np.empty(n))
    if store_draws:out['mc64_raw_draws']=np.empty((64,n,5),np.float64)
    times={name+'_probability_seconds':0. for name in ('map','mc16','mc64','mc256','secondary64')}
    times.update(weight_sampling_and_design_seconds=sampling_seconds,
        **{name+'_moment_seconds':0. for name in ('mc16','mc64','mc256','secondary64')},
        **{name+'_total_prediction_seconds':0. for name in ('map','mc16','mc64','mc256','secondary64')})
    for start in range(0,n,chunk):
        stop=min(start+chunk,n);zz=z[start:stop]
        began=time.perf_counter();out['map_raw_p'][start:stop]=theta_probabilities(theta,zz)
        map_seconds=time.perf_counter()-began
        times['map_probability_seconds']+=map_seconds;times['map_total_prediction_seconds']+=map_seconds
        passes=[('mc16',bank[:16]),('mc64',bank[:64]),('mc256',bank)]
        if secondary is not None:passes.append(('secondary64',secondary))
        for label,weights in passes:
            total_began=time.perf_counter();began=total_began
            logits=(zz@weights.reshape(len(weights)*4,z.shape[1]).T).reshape(len(zz),len(weights),4).transpose(1,0,2)
            draws=softmax(np.concatenate((np.zeros((*logits.shape[:2],1)),logits),axis=2),axis=2)
            times[label+'_probability_seconds']+=time.perf_counter()-began
            began=time.perf_counter();mean=draws.mean(0);mean/=mean.sum(1,keepdims=True)
            pe=entropy(mean);eh=entropy(draws).mean(0);mi=pe-eh
            if mi.min() < -1e-12:raise ArithmeticError('Negative MI beyond roundoff')
            out[label+'_raw_p'][start:stop]=mean
            for suffix,value in (('mi',np.maximum(mi,0)),('predictive_entropy',pe),('expected_entropy',eh)):
                out[label+'_'+suffix][start:stop]=value
            if store_draws and label=='mc64':out['mc64_raw_draws'][:,start:stop]=draws
            times[label+'_moment_seconds']+=time.perf_counter()-began
            times[label+'_total_prediction_seconds']+=time.perf_counter()-total_began
    return out,times
