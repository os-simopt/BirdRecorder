# Local SSD weights

`epoch_10_model.pt` contains only the model state dictionary and is included
in the repository. It can be loaded with PyTorch's restricted weights loader.
`epoch_10.pt` is the original training checkpoint, including optimizer state;
it is excluded from Git by `.gitignore`. To use that local file for inference,
pass `--checkpoint Detection/weights/epoch_10.pt --allow-pickle-checkpoint`.
Both files come from training run
`oldnew_50000samples-100epochs-single_resnet34_04`; epoch 10 was retained
for evaluation after a 100-epoch training schedule.

SHA-256 values:

```text
epoch_10_model.pt  f78f3f473f81d4f8400647a9e1e1c7889e5965e21544e9c0af9cf95720743ec0
epoch_10.pt        6e92ea3f14a59c695d0b47ab79f61b0a373a5e166b33805ac6e3d8f80ff92451
```

The single-class model uses `label_num=1` and a ResNet-34 backbone. Checkpoint
loading is strict, so incompatible architectures fail explicitly.
