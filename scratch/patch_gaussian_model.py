from pathlib import Path

path = Path("core/scene/gaussian_model.py")
text = path.read_text(encoding="utf-8")

old_snippet = """            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
            
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)"""

new_snippet = """            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]
        if self._motion_component_logits is not None:
            resp_lr = getattr(training_args, "motion_components_responsibilities_lr", 0.01)
            l.append({'params': [self._motion_component_logits], 'lr': resp_lr, 'name': 'motion_component_logits'})

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)"""

if old_snippet in text:
    text = text.replace(old_snippet, new_snippet, 1)
    path.write_text(text, encoding="utf-8")
    print("Patched gaussian_model.py successfully!")
else:
    print("Snippet not found, check lines.")
