# Adding an AI character generator to pygame

![screenshot](assets/pygame-tutorial-1.png)

For this tutorial we'll use a pre-trained [HyperGAN](https://www.github.com/HyperGAN/HyperGAN) model.

### Install the requirements

Use Python 3.11, 3.12 or 3.13. The model runs on [LiteRT](https://ai.google.dev/edge/litert), the new home of TensorFlow Lite.

```sh
pip install -r requirements.txt
```

### Download the tflite generator

Download the generator [https://hypergan.s3-us-west-1.amazonaws.com/0.10/tutorial1.tflite](https://hypergan.s3-us-west-1.amazonaws.com/0.10/tutorial1.tflite) (13.9 MB)

```sh
wget https://hypergan.s3-us-west-1.amazonaws.com/0.10/tutorial1.tflite
```

### Load the tflite model

```python
import numpy as np
from ai_edge_litert.interpreter import Interpreter

# Load TFLite model and allocate tensors.
interpreter = Interpreter(model_path="tutorial1.tflite")
interpreter.allocate_tensors()
```
### Sample the tflite model to a surface
```python

def sample():
  input_details = interpreter.get_input_details()
  output_details = interpreter.get_output_details()

  # Set the 'latent' input tensor.
  input_shape = input_details[0]['shape']
  latent = (np.random.random_sample(input_shape) - 0.5) * 2.0
  input_data = np.array(latent, dtype=np.float32)
  interpreter.set_tensor(input_details[0]['index'], input_data)

  interpreter.invoke()
  
  # Get the output image and transform it for display
  result = interpreter.get_tensor(output_details[0]['index'])
  result = np.reshape(result, [256,256,3])
  result = (result + 1.0) * 127.5
  result = pygame.surfarray.make_surface(result)
  result = pygame.transform.rotate(result, -90)
  return result
```

### Init pygame

```python
import pygame
pygame.init()
display = pygame.display.set_mode((300, 300))
```
### Display the surface
```python
surface = sample()
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
    display.blit(surface, (0, 0))
    pygame.display.update()
pygame.quit()
```

### Randomize the latent variable

In the event loop:

```python
if event.type == pygame.KEYDOWN:
    if event.key == pygame.K_SPACE:
      surface = sample()
```

This runs the generator for a new random sample with each press of the space key.

![screenshot](assets/pygame-tutorial-2.png)
![screenshot](assets/pygame-tutorial-3.png)
![screenshot](assets/pygame-tutorial-4.png)
![screenshot](assets/pygame-tutorial-5.png)

### An issue: this uses the CPU not the GPU.

This technique uses the tflite interpreter which was created for mobile devices.

On desktop, it is not GPU accelerated.  Unanswered question about this here: https://stackoverflow.com/questions/56184013/tensorflow-lite-gpu-support-for-python

### Putting it all together

See [pygame-tutorial.py](pygame-tutorial.py)

## Create your own model

If you want to train a model from scratch, you will need:

* a GPU
* a [HyperGAN](https://www.github.com/HyperGAN/HyperGAN) training environment
* a dataset directory of images to train against

### Train your model

```sh
pip install "hypergan[all]"
hypergan new --project my_gan --dataset [dataset]
hypergan train my_gan/configs/dcgan.toml -n my_gan_dcgan
```

This will take several hours.  You can follow the training progress in the browser at http://127.0.0.1:8765.

When you are satisfied with the results, run `hypergan stop my_gan_dcgan`. It saves a checkpoint before stopping.


### Build your model

```sh
hypergan build my_gan_dcgan -t onnx -o my_gan.onnx
```

This will generate an ONNX file. HyperGAN 2 no longer builds `tflite` files, so the script above cannot load it. Run it with ONNX Runtime instead, as shown in the [deployment guide](https://github.com/HyperGAN/HyperGAN/blob/master/docs/deployment.md).

### Fine tune your results

There are many differing configurations you can use to train your GAN and each decision will effect the final output.

You can see all the starter templates with:

```sh
hypergan new --list
```

More information and help can be found in the [discord](https://discord.gg/t4WWBPF).

### References

* https://ai.google.dev/edge/litert/inference
* https://www.github.com/HyperGAN/HyperGAN

