"""Synthetic-only mathematical checks; never train on diploma requests."""
import unittest
import numpy as np
from scipy.linalg import cho_solve,solve_triangular
from scipy.special import softmax
from .common import TRAINING,POSTERIOR,REPRESENTATIONS,HEADS
from .modeling import (reference_theta,design,prior_matrix,objective,factor,refine,
    NumericalFailure,samples,theta_probabilities,predict)


class LaplaceTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(3310);self.z=design(self.rng.normal(size=(31,2)))
        self.y=np.arange(31)%5;self.w=self.rng.uniform(.1,2,size=31);self.theta=self.rng.normal(size=(4,3))*.3

    def test_reference_gauge_probabilities_and_centered_prior(self):
        coef=self.rng.normal(size=(5,2));bias=self.rng.normal(size=5);theta=reference_theta(coef,bias)
        np.testing.assert_allclose(theta_probabilities(theta,self.z),softmax(self.z[:,:-1]@coef.T+bias,axis=1),atol=2e-16)
        centered=coef-coef.mean(0)
        self.assertAlmostEqual(theta.ravel()@prior_matrix(3,1.)@theta.ravel(),np.square(centered).sum(),places=13)

    def test_flat_intercept_prior(self):
        P=prior_matrix(3,2.);ix=np.arange(2,12,3)
        np.testing.assert_array_equal(P[ix],np.zeros((4,12)));np.testing.assert_array_equal(P[:,ix],np.zeros((12,4)))
        self.assertGreater(np.linalg.eigvalsh(P[np.ix_(np.setdiff1d(np.arange(12),ix),np.setdiff1d(np.arange(12),ix))]).min(),0)

    def test_gradient_and_Hessian_finite_differences(self):
        theta=self.theta.copy();_,g,H=objective(theta,self.z,self.y,self.w,.7)
        for i in range(theta.size):
            flat=theta.ravel();old=flat[i];flat[i]=old+1e-6
            plus,gp,_=objective(theta,self.z,self.y,self.w,.7)
            flat[i]=old-1e-6;minus,gm,_=objective(theta,self.z,self.y,self.w,.7);flat[i]=old
            self.assertAlmostEqual((plus-minus)/2e-6,g[i],places=7)
            np.testing.assert_allclose((gp-gm)/2e-6,H[:,i],atol=3e-9,rtol=1e-8)

    def test_weighted_SUM_not_mean(self):
        a=objective(self.theta,self.z,self.y,self.w,2.)
        b=objective(self.theta,np.tile(self.z,(2,1)),np.tile(self.y,2),np.tile(self.w,2),1.)
        for x,y in zip(a,b):np.testing.assert_allclose(y,2*x,rtol=1e-14,atol=1e-14)

    def test_unclipped_extreme_logits(self):
        theta=np.zeros((4,3));theta[0,-1]=1000
        loss,g,H=objective(theta,self.z,np.zeros(31,dtype=int),self.w,1.)
        self.assertAlmostEqual(loss,1000*self.w.sum(),places=9);self.assertTrue(np.isfinite(g).all());self.assertTrue(np.isfinite(H).all())

    def test_factor_rejects_bad_precision(self):
        for H in (np.array([[np.nan]]),np.array([[np.inf]]),np.zeros((0,0)),np.ones((2,3)),np.diag([-1.,1.]),np.ones((2,2)),np.array([[2.,1.],[0.,2.]])):
            with self.assertRaises((ArithmeticError,np.linalg.LinAlgError)):factor(H,TRAINING)

    def test_sampling_orientation_and_covariance_operator(self):
        A=self.rng.normal(size=(12,12));H=A.T@A+np.eye(12);L,_=factor(H,TRAINING)
        Z=self.rng.normal(size=(256,12));draws=samples(self.theta,L,Z)
        delta=draws.reshape(256,12)-self.theta.ravel()
        np.testing.assert_allclose(delta@L,Z,atol=2e-15)
        operator=solve_triangular(L.T,np.eye(12),lower=False)
        np.testing.assert_allclose(operator@operator.T,cho_solve((L,True),np.eye(12)),atol=2e-16)

    def test_nested_common_banks(self):
        z=np.random.default_rng(331017).standard_normal((256,12));L=np.eye(12)
        all_samples=samples(self.theta,L,z)
        np.testing.assert_array_equal(all_samples[:16],samples(self.theta,L,z[:16]))
        np.testing.assert_array_equal(all_samples[:64],samples(self.theta,L,z[:64]))

    def test_same_weight_draw_shared_between_requests(self):
        x=np.tile(np.array([[.4,-.2]]),(7,1));Z=self.rng.normal(size=(256,12));B=self.rng.normal(size=(64,12))
        a,_=predict(self.theta,np.eye(12),x,Z,B,store_draws=True,chunk=3)
        for i in range(1,7):np.testing.assert_allclose(a['mc64_raw_draws'][:,i],a['mc64_raw_draws'][:,0],atol=2e-16)
        np.testing.assert_allclose(a['mc64_raw_p'],a['mc64_raw_draws'].mean(0),atol=2e-16)

    def test_prediction_chunk_invariance_and_zero_deviations_MI(self):
        x=self.z[:,:-1];Z=np.zeros((256,12));B=np.zeros((64,12))
        a,t=predict(self.theta,np.eye(12),x,Z,B,store_draws=True,chunk=7)
        b,_=predict(self.theta,np.eye(12),x,Z,B,store_draws=True,chunk=31)
        for name in a:np.testing.assert_allclose(a[name],b[name],atol=3e-15)
        for count in (16,64,256):
            np.testing.assert_allclose(a[f'mc{count}_raw_p'],a['map_raw_p'],atol=3e-15)
            # A 256-term entropy mean accumulates float64 rounding even when
            # every draw is identical; use its dimension-scaled error bound.
            self.assertLess(float(a[f'mc{count}_mi'].max()),64*np.finfo(np.float64).eps)
            self.assertGreaterEqual(t[f'mc{count}_total_prediction_seconds'],t[f'mc{count}_probability_seconds'])

    def test_refinement_convergence_and_inverse(self):
        result=refine(np.zeros((4,3)),self.z,self.y,self.w,.7,TRAINING)
        self.assertLessEqual(result['trace'][-1]['newton_decrement_half'],1e-8)
        self.assertTrue(result['trace'][-1]['converged_before_step']);self.assertLessEqual(result['accepted_steps'],25)
        np.testing.assert_allclose(result['precision']@result['covariance'],np.eye(12),atol=2e-14)
        for item in result['trace'][:-1]:
            self.assertLessEqual(item['objective_after'],item['line_search'][-1]['armijo_bound'])
            self.assertLessEqual(item['halvings'],30)

    def test_terminal_failure_no_fallback(self):
        settings=dict(TRAINING,max_newton_steps=0)
        with self.assertRaises(NumericalFailure) as caught:refine(self.theta,self.z,self.y,self.w,.7,settings)
        self.assertEqual(len(caught.exception.trace),1);self.assertIn('budget',str(caught.exception))

    def test_fixed_registration_sizes(self):
        self.assertEqual(len(REPRESENTATIONS),6);self.assertNotIn('raw',REPRESENTATIONS)
        self.assertEqual(len(HEADS)*len(REPRESENTATIONS),24);self.assertEqual(POSTERIOR['dimension'],260)
        self.assertEqual((POSTERIOR['bank_seed'],POSTERIOR['secondary_bank_seed']),(331017,331027))


if __name__=='__main__':unittest.main()
