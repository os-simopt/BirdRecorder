# Third-party code

`model.py` is adapted from NVIDIA's SSD300 PyTorch implementation. The
default-box layout in `ssd_boxes.py` and the matching/loss formulas in
`train.py` follow the same implementation. The upstream SSD code is licensed
under Apache License 2.0. Its copyright and license notice is retained in
`model.py`. The Apache 2.0 license is available at
<https://www.apache.org/licenses/LICENSE-2.0>.

SAHI is used as a dependency for slice generation and GREEDYNMM merging. Its
license and source are available at <https://github.com/obss/sahi>.
