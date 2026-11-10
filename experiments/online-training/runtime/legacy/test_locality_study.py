import unittest
from types import SimpleNamespace
from locality_study import GROUPS,select_parameters


class LocalityTests(unittest.TestCase):
    def test_subset_removes_inactive_adapters(self):
        import torch
        for group,names in GROUPS.items():
            head=torch.nn.Module();layers={}
            for name in GROUPS['all8']:
                wrapper=torch.nn.Module();wrapper.base=torch.nn.Linear(4,4,bias=False)
                for p in wrapper.base.parameters():p.requires_grad_(False)
                wrapper.A=torch.nn.ParameterList([torch.nn.Parameter(torch.randn(2,4))])
                wrapper.B=torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(4,2))])
                setattr(head,name,wrapper);layers[name]=wrapper
            lh=SimpleNamespace(head=head,lins=layers)
            selected=select_parameters(lh,group)
            self.assertEqual(len(selected),2*len(names))
            self.assertEqual(sum(p.numel() for p in selected),16*len(names))
            for name in GROUPS['all8']:
                if name in names:self.assertIs(getattr(head,name),layers[name])
                else:
                    self.assertIs(getattr(head,name),layers[name].base)
                    self.assertFalse(layers[name].A[0].requires_grad)
                    self.assertFalse(layers[name].B[0].requires_grad)
            self.assertEqual({id(p) for p in head.parameters() if p.requires_grad},{id(p) for p in selected})


if __name__=='__main__':unittest.main()
