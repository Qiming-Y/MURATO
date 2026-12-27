"""Feasibility and first-order direction of the actual hybrid projection."""
import sys
from pathlib import Path
import unittest
import torch
from agents import MADDPGAgent

class ProjectionTests(unittest.TestCase):
    def test_extreme_inputs_and_variable_offload_dimensions(self):
        torch.manual_seed(71)
        for n in (3, 5, 8):
            x = torch.randn(128, 13+n, dtype=torch.float64) * 100
            x[0] = -20
            x[1] = 0
            y = MADDPGAgent._project_combined_action(x)
            self.assertTrue(bool(torch.isfinite(y).all()))
            self.assertTrue(bool((y >= 0).all() and (y <= 1+1e-12).all()))
            torch.testing.assert_close(y[:, :12].sum(-1), torch.ones(128, dtype=y.dtype))
            torch.testing.assert_close(y[:, 13:].sum(-1), torch.ones(128, dtype=y.dtype))
            torch.testing.assert_close(MADDPGAgent._project_combined_action(y), y)

    def test_projected_negative_gradient_is_first_order_nonascending(self):
        torch.manual_seed(72)
        for dtype, tol in ((torch.float64, 1e-11), (torch.float32, 5e-6)):
            for epsilon in (1e-5, 1e-3, 0.1, 10):
                x = MADDPGAgent._project_combined_action(torch.randn(4096, 16, dtype=dtype))
                g = torch.randn_like(x)
                y = MADDPGAgent._project_combined_action(x-epsilon*torch.nn.functional.normalize(g,dim=-1))
                derivative = (g*(y-x)).sum(-1)
                self.assertLessEqual(float(derivative.max()), tol)
                # Projection variational inequality with the feasible base point.
                z = x-epsilon*torch.nn.functional.normalize(g,dim=-1)
                self.assertLessEqual(float(((z-y)*(x-y)).sum(-1).max()), tol)

    def test_projection_backpropagates_finite_actor_gradient(self):
        x = torch.tensor([[.1]*12+[.5]+[.3]*3], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(MADDPGAgent._project_combined_action, (x,)))

if __name__ == '__main__':
    unittest.main()
