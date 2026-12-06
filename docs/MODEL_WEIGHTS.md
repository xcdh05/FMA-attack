# Model checkpoints

The experiments used six ImageNet classifiers with 1,000 output classes. The checkpoint architecture, local filename, and download source used for each model are listed below. Generation scripts loaded the matching local checkpoint through `weights_path` or `weight_path`.

| torchvision constructor | Filename used in the experiments | Download                                                                                                                 |
| ----------------------- | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `alexnet`               | `alexnet-owt-7be5be79.pth`       | [torchvision](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth)                                              |
| `densenet121`           | `densenet121-a639ec97.pth`       | [torchvision](https://download.pytorch.org/models/densenet121-a639ec97.pth)                                                |
| `mobilenet_v2`          | `mobilenet_v2-b0353104.pth`      | [torchvision](https://download.pytorch.org/models/mobilenet_v2-b0353104.pth)                                             |
| `resnet18`              | `resnet18-f37072fd.pth`           | [torchvision](https://download.pytorch.org/models/resnet18-f37072fd.pth)                                                  |
| `vit_b_16`              | `vit_b_16-c867db91.pth`          | [torchvision](https://download.pytorch.org/models/vit_b_16-c867db91.pth)                                                 |
| `vit_b_32`              | `vit_b_32-d86f8d99.pth`          | [torchvision](https://download.pytorch.org/models/vit_b_32-d86f8d99.pth)                                                 |

The SHA-256 values below are for the local weight files inspected during packaging.

```text
alexnet-owt-7be5be79.pth    7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02
densenet121-a639ec97.pth   d30c15e1fa83e941a44f2e63c41ec2a11fd4715f5c0e8b792115d00a2286039d
mobilenet_v2-b0353104.pth  b03531047ffacf1e2488318dcd2aba1126cde36e3bfe1aa5cb07700aeeee9889
resnet18-f37072fd.pth      f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec
vit_b_16-c867db91.pth      c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9
vit_b_32-d86f8d99.pth      d86f8d99b3c385515d1111e2a55e6f52347e8766bb4f29375eccf89fa6bbadb4
```
