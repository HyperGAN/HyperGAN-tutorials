image
Train a custom cifar generator using hypergan

## Step 1: Acquire the dataset

There are a lot of publicly available datasets and you can create your own. [www.academictorrents.com] is an amazing p2p way to find datasets.

We will use a small dataset of cifar.  From [https://pjreddie.com/projects/cifar-10-dataset-mirror/]

`wget http://pjreddie.com/media/files/cifar.tgz`

`tar xvzf cifar.tgz`

## Step 2: Install HyperGAN

To train with HyperGAN, you should have a GPU.  CPU training is extremely slow.

HyperGAN 2 needs Python 3.11 to 3.14 and trains with PyTorch. The `all` extra installs everything this tutorial uses.

`pip3 install "hypergan[all]" --upgrade`

Detailed installation instructions can be found [https://github.com/HyperGAN/HyperGAN#install]

## Step 3: Train with the default config

Create a project for the dataset. HyperGAN reads the image sizes and writes a matching DCGAN configuration to `my_cifar/configs/dcgan.toml`.

`hypergan new --project my_cifar --dataset cifar/train --resolution 32`

Then start training. `-n` names the run so that you can refer to it later. Choose a name that is not also a folder here: `hypergan stop` would look at the folder instead of the run.

`hypergan train my_cifar/configs/dcgan.toml -n cifar-dcgan`

If everything is set up correctly, your GAN should start training after a small load time. You can follow it in the browser at http://127.0.0.1:8765, and `hypergan stop cifar-dcgan` saves a checkpoint and stops it.

## Step 4: Try other configurations to increase quality

Configurations define the GAN network topology, training regimine, as well as hyperparameters.  This means different configurations can lead to very different trained generators.

HyperGAN includes several starter templates.  We can list all of them with:

`hypergan new --list`

Lets choose resnet, which has a residual generator and a critic with skip connections.

`hypergan new --project my_resnet --template resnet --dataset cifar/train --resolution 32`

This will create `my_resnet/configs/resnet.toml`.  You can edit that file if you'd like to see how the network is configured.

We can train with our new configuration by passing its path.

`hypergan train my_resnet/configs/resnet.toml -n cifar-resnet`


Note you can train multiple HyperGAN models concurrently.

To restrict the gpu being used add `CUDA_VISIBLE_DEVICES=0`
Use nvidia-smi to figure out which cards number should be set.

## Step 5: Build your creation

`hypergan build cifar-dcgan -t onnx -o cifar.onnx`

This will create a `cifar.onnx` file from the latest checkpoint.  You can build another run by using its name. This is the separated generator for your model, without the parts that are only needed for training.

You can run this ONNX model in your apps and games. HyperGAN can also build a web app and Unity, Unreal and Godot kits; see the [deployment guide](https://github.com/HyperGAN/HyperGAN/blob/master/docs/deployment.md).

## Step 6: Share your creation

HyperGAN is more than a tool to build GANs.  It's a community driven project where you can share your creations.

Join the community discord and post to the #showcase room.
