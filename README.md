# MLP MNIST Metal

Proyecto educativo en C++ y Metal para entrenar desde cero un Perceptron
Multicapa que reconoce digitos MNIST del 0 al 9. No usa PyTorch,
TensorFlow, CoreML, MPSGraph ni librerias de machine learning.

Arquitectura exacta:

```text
784 -> 512 -> 256 -> 128 -> 64 -> 10
```

Dropout es configurable con `--dropout`. Por defecto esta en `0` para conservar
el comportamiento base, pero puedes activar regularizacion durante entrenamiento
con valores como `0.1` o `0.2`. En inferencia nunca se aplica dropout.

## Que es un MLP

Un MLP es una red neuronal totalmente conectada. Cada neurona recibe todas las
salidas de la capa anterior, calcula `W*x + b` y pasa el resultado por una
funcion de activacion. En este proyecto las capas ocultas usan ReLU y la capa
final produce 10 logits, uno por digito.

## MNIST como vector de 784 valores

Cada imagen MNIST mide 28x28 pixeles en escala de grises. El cargador IDX lee
los bytes originales, convierte cada pixel `uint8` a `float`, lo escala a
`[0, 1]` dividiendo entre `255.0`, y despues aplica la misma normalizacion del
proyecto Python:

```text
x = (x - 0.1307) / 0.3081
```

Luego la imagen se representa como un vector:

```text
28 * 28 = 784 floats
```

Los pesos se guardan en arreglos contiguos `row-major`, donde la fila
corresponde a la neurona de salida.

## Forward propagation

Para cada capa densa, Metal ejecuta `dense_forward_kernel`. Cada thread calcula
una neurona de salida:

```text
output[j] = sum_i W[j, i] * input[i] + b[j]
```

Despues de cada capa oculta, `relu_kernel` aplica:

```text
max(0, x)
```

La capa final deja logits. `softmax_cross_entropy_kernel` calcula softmax de
forma estable restando el logit maximo antes de aplicar `exp`, y luego calcula
la perdida Cross Entropy.

## Backpropagation

El error de salida se calcula como:

```text
softmax(logits) - one_hot(label)
```

Luego se propaga hacia atras capa por capa:

- `dense_input_delta_kernel` calcula el gradiente que llega a la capa anterior.
- `relu_backward_kernel` aplica la derivada de ReLU.
- `relu_dropout_backward_kernel` aplica la derivada de ReLU y la mascara de
  dropout cuando dropout esta activo.
- `dense_backward_kernel` calcula gradientes de pesos y bias.
- `sgd_update_kernel` actualiza pesos y bias con SGD.

La inicializacion de pesos usa He:

```text
N(0, sqrt(2 / fan_in))
```

Los bias se inicializan en cero.

## Que se ejecuta en GPU

Se ejecutan en Metal:

- Capas densas del forward.
- ReLU.
- Softmax + Cross Entropy.
- Delta de salida.
- Propagacion de deltas.
- Gradientes de pesos y bias.
- Actualizacion SGD.

El CPU carga datos IDX, normaliza imagenes, prepara buffers, lanza kernels y
muestra resultados.

## Como Metal paraleliza

Los kernels se lanzan como grillas 1D. En capas densas, cada thread calcula una
neurona. En gradientes y SGD, cada thread procesa un peso o un bias. Esto
mantiene las operaciones pesadas en GPU y deja al CPU como coordinador.

## Source File Guide

The project is intentionally small. Each file has one clear role in the MLP
pipeline.

### `src/main.mm`

This is the program entry point. It does not implement neural network math
directly. Its job is orchestration:

- Reads command-line options such as `--epochs`, `--lr`, `--data`,
  `--train-limit`, and `--test-limit`.
- Builds the paths to the MNIST IDX files.
- Calls `load_mnist_dataset` to load training and test data.
- Creates the `MLPMetal` model.
- Runs the training loop for the requested number of epochs.
- Runs evaluation on the test set.
- Prints final accuracy and example predictions.

MLP theory connection: `main.mm` controls the experiment. It decides how many
epochs are used, what learning rate SGD uses, and when the model is evaluated.
It is the equivalent of the high-level training script in a machine learning
project.

### `src/mnist_loader.hpp`

This header declares the `MNISTDataset` structure and the dataset loading
function:

```cpp
MNISTDataset load_mnist_dataset(const std::string& image_path,
                                const std::string& label_path);
```

`MNISTDataset` stores:

- `images`: all normalized image pixels as `float`.
- `labels`: the expected digit labels as `uint8_t`.
- `rows` and `cols`: expected to be `28` and `28`.

MLP theory connection: the input layer has 784 neurons because every 28x28
MNIST image is flattened into a vector:

```text
28 * 28 = 784
```

### `src/mnist_loader.cpp`

This file implements IDX parsing. MNIST IDX files store integer headers in
big-endian byte order, so the loader manually reads 32-bit values with
`read_be_u32`.

It verifies:

- Image magic number is `2051`.
- Label magic number is `2049`.
- Image count equals label count.
- Image shape is exactly `28x28`.

Then it normalizes each pixel:

```cpp
const float pixel = static_cast<float>(raw_images[i]) / 255.0f;
dataset.images[i] = (pixel - MNIST_MEAN) / MNIST_STD;
```

MLP theory connection: neural networks train more reliably when numeric inputs
are scaled. Here, pixels move from integer range `[0, 255]` to the normalized
MNIST distribution used by the Python project. Black becomes about `-0.424`
and white becomes about `2.821`.

### `src/mlp_metal.hpp`

This header exposes the C++ interface of the model:

```cpp
class MLPMetal {
public:
    float train_epoch(...);
    EvaluationResult evaluate(...);
    int predict(const float* image);
    std::vector<float> predict_logits(const float* image);
};
```

It hides the Metal implementation behind an internal `Impl` object.

MLP theory connection: this is the public abstraction of the neural network.
From outside, the model can train, evaluate, and predict. The caller does not
need to know how Metal buffers or GPU command encoders work.

### `src/mlp_metal.mm`

This is the core file. It connects C++ training logic to Metal GPU kernels.
The `.mm` extension means Objective-C++, which is needed because Apple's Metal
API is exposed through Objective-C objects.

It creates:

- The Metal device.
- The Metal command queue.
- The compiled shader library `mlp_kernels.metallib`.
- One compute pipeline per kernel.
- GPU buffers for activations, deltas, weights, bias, gradients, probabilities,
  and loss.

It defines the exact architecture:

```cpp
constexpr std::array<uint32_t, 6> kLayerSizes = {784, 512, 256, 128, 64, 10};
```

It initializes weights with He initialization:

```text
N(0, sqrt(2 / fan_in))
```

That is appropriate for ReLU networks because it keeps activation magnitudes
more stable across layers.

During training, `train_sample` performs the complete MLP learning step:

1. Copies one normalized image into the input activation buffer.
2. Encodes forward propagation kernels.
3. Encodes softmax + cross entropy.
4. Encodes output error calculation.
5. Encodes backpropagation kernels from last layer to first layer.
6. Encodes SGD updates for all weights and bias values.
7. Commits the Metal command buffer and waits for completion.
8. Reads the scalar loss from the shared Metal buffer.

MLP theory connection: this file is where the mathematical training algorithm
is scheduled. It does not compute every dot product on the CPU. Instead, it
launches GPU kernels that implement the forward pass, backward pass, and SGD.

### `src/utils.hpp`

This file contains small helpers:

- `Timer`: measures elapsed training/evaluation time.
- `join_path`: builds file paths.
- `effective_limit`: interprets `0` as "use the full dataset".
- `print_progress`: prints average loss during training.

MLP theory connection: this file is not part of the neural network math. It
supports experiment execution and readable output.

### `shaders/mlp_kernels.metal`

This file contains the GPU programs written in Metal Shading Language. These
are the operations that run on the GPU.

In Metal, a `kernel` is a function executed many times in parallel by GPU
threads. The parameter:

```cpp
uint gid [[thread_position_in_grid]]
```

is the index of the current GPU thread. In this project, kernels use a 1D grid:
thread `0` works on element `0`, thread `1` works on element `1`, and so on.
That is how dense neurons, activations, gradients, weights, and bias values are
processed in parallel.

The `device` pointers are GPU-visible buffers. For example:

```cpp
device const float* weights
device const float* input
device float* output
```

mean "read weights from a Metal buffer, read input activations from another
Metal buffer, and write output activations into a third Metal buffer."

The `constant` parameters are small values passed to the kernel, such as layer
sizes or the learning rate.

#### `dense_forward_kernel`

Computes one dense layer:

```text
output[j] = W[j] dot input + b[j]
```

In MLP theory, every fully connected layer applies an affine transformation:

```text
z = W a + b
```

where:

- `a` is the activation vector from the previous layer.
- `W` is the weight matrix.
- `b` is the bias vector.
- `z` is the pre-activation vector of the next layer.

This kernel maps one GPU thread to one output neuron. If `gid = 25`, that thread
computes output neuron `25` by multiplying row `25` of the weight matrix with
the full input vector.

The weights are stored in row-major format:

```text
weights[out * input_size + in]
```

So each row contains all incoming weights for one output neuron.

For example, in the first layer:

```text
input_size = 784
output_size = 512
```

Metal launches 512 useful threads. Each thread computes one of the 512 hidden
neurons.

#### `relu_kernel`

Applies ReLU:

```text
relu(x) = max(0, x)
```

In MLP theory, if the model only used dense layers, the full network would
collapse into one linear transformation. ReLU adds non-linearity, allowing the
network to learn curved decision boundaries.

This kernel modifies the activation buffer in place:

```text
if value < 0, write 0
if value >= 0, keep value
```

It is used after the hidden layers:

```text
784 -> 512 -> ReLU
512 -> 256 -> ReLU
256 -> 128 -> ReLU
128 -> 64  -> ReLU
64  -> 10  -> logits
```

The output layer does not use ReLU because classification needs raw logits for
softmax and cross entropy.

#### `dropout_kernel`

Applies inverted dropout to hidden activations during training:

```text
activation = activation * mask
mask = 0 or 1 / (1 - dropout_rate)
```

In MLP theory, dropout is a regularization technique. During training, some
hidden activations are randomly set to zero, which prevents the network from
depending too strongly on one exact group of neurons.

This project uses inverted dropout. If dropout is `0.1`, the keep probability
is `0.9`, and active neurons are multiplied by:

```text
1 / 0.9
```

That scaling keeps the expected activation magnitude similar during training
and inference. Because of inverted dropout, inference does not need any dropout
scaling.

The dropout mask is generated on the CPU and copied to a Metal buffer. This
kernel applies it in parallel:

```text
values[gid] = values[gid] * mask[gid]
```

During evaluation and prediction, this kernel is not used.

#### `softmax_cross_entropy_kernel`

Converts final logits into probabilities and computes the loss. It uses a
numerically stable softmax by subtracting the maximum logit before exponentials:

```text
softmax_i = exp(logit_i - max_logit) / sum_j exp(logit_j - max_logit)
loss = -log(softmax_label)
```

In MLP classification, the final layer produces logits:

```text
logits[0], logits[1], ..., logits[9]
```

These are raw scores, not probabilities. Softmax converts them into a
probability distribution where all values are positive and sum to 1.

Cross entropy then measures how wrong the model is for the true label:

```text
loss = -log(probability_of_correct_digit)
```

If the correct digit is `7` and the model gives digit `7` high probability, the
loss is low. If it gives digit `7` low probability, the loss is high.

The kernel first finds the largest logit:

```text
max_logit = max(logits)
```

Then it computes:

```text
exp(logit_i - max_logit)
```

Subtracting `max_logit` is a standard numerical-stability trick. It avoids very
large exponentials without changing the final softmax probabilities.

This kernel runs as one thread because the output layer has only 10 logits, so
the simple loop is clear and sufficient for this educational implementation.

#### `output_delta_kernel`

Computes the derivative of softmax + cross entropy:

```text
delta = softmax(logits) - one_hot(label)
```

In backpropagation, each layer needs an error signal. For a softmax output with
cross entropy loss, the derivative has a very convenient form:

```text
dL/dlogits = probabilities - one_hot(label)
```

Example, if the true label is `3`:

```text
one_hot = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
```

So for the correct class, the delta is:

```text
probability[3] - 1
```

For every other class:

```text
probability[i] - 0
```

This is the starting point of backpropagation. The kernel uses one GPU thread
per output class, so 10 threads compute the 10 output deltas.

#### `dense_input_delta_kernel`

Propagates error backward through a dense layer:

```text
delta_input = W^T * delta_output
```

In MLP theory, after computing the error of the current layer, we need to know
how much error should be assigned to the previous layer. For a dense layer:

```text
z = W a + b
```

the gradient with respect to the input activation `a` is:

```text
dL/da = W^T dL/dz
```

That is exactly what this kernel computes.

Each GPU thread computes one element of `delta_input`. If `gid = 40`, that
thread computes the error signal for input neuron `40` by summing contributions
from all output neurons:

```text
sum_out W[out, 40] * delta_out[out]
```

This is how error flows backward from deeper layers to earlier layers.

#### `relu_backward_kernel`

Applies the derivative of ReLU:

```text
relu'(x) = 1 if x > 0 else 0
```

Backpropagation must pass through every operation used in the forward pass.
Since hidden layers apply ReLU, the backward pass must multiply by the ReLU
derivative.

If a ReLU output was positive, gradient passes through:

```text
delta_z = delta_activation
```

If a ReLU output was zero, the neuron was inactive, so gradient is blocked:

```text
delta_z = 0
```

The kernel uses the activation value saved from the forward pass to decide
whether the neuron was active.

#### `relu_dropout_backward_kernel`

Backpropagates through both ReLU and dropout:

```text
delta_z = delta_activation * relu_derivative * dropout_mask
```

When dropout is enabled, the forward pass does:

```text
activation_after_dropout = activation_after_relu * mask
```

The backward pass must use the same mask. If a neuron was dropped during the
forward pass, it should not receive gradient from that sample.

This kernel combines both hidden-layer backward operations:

```text
if activation > 0:
    delta_z = delta_activation * mask
else:
    delta_z = 0
```

The mask may be `0` or `1 / keep_probability`, so it both blocks dropped
neurons and preserves the inverted-dropout scaling for active neurons.

#### `dense_backward_kernel`

Computes gradients for weights and bias:

```text
dW[j, i] = delta_output[j] * input_activation[i]
db[j] = delta_output[j]
```

This kernel computes the parameter gradients for one dense layer.

For a dense neuron:

```text
z[j] = sum_i W[j, i] * input_activation[i] + b[j]
```

the derivatives are:

```text
dL/dW[j, i] = dL/dz[j] * input_activation[i]
dL/db[j]    = dL/dz[j]
```

In code:

```text
grad_weights[gid] = delta_out[out] * input_activation[in]
grad_bias[out] = delta_out[out]
```

The kernel treats weights and bias as one logical 1D work range:

- Threads `0` to `total_weights - 1` compute weight gradients.
- Threads after that compute bias gradients.

Because training is sample-by-sample, these gradients are for one image at a
time. There is no mini-batch accumulation in this version.

#### `sgd_update_kernel`

Updates parameters using simple SGD:

```text
W = W - learning_rate * dW
b = b - learning_rate * db
```

This is where learning actually modifies the model.

Backpropagation tells us the direction in which each weight increased the loss.
SGD moves the weight in the opposite direction:

```text
new_parameter = old_parameter - learning_rate * gradient
```

If a weight contributed to a wrong prediction, its gradient pushes it toward a
value that should reduce future loss. Repeating this over many samples slowly
changes the network from random weights into useful digit-recognition weights.

Like `dense_backward_kernel`, this kernel uses one work range for both weights
and bias:

- One GPU thread updates one weight.
- One GPU thread updates one bias.

The learning rate passed from C++ may decay over epochs. For example, with
default scheduling, `--lr 0.01 --epochs 6` uses `0.01` for epochs 1-3 and
`0.005` for epochs 4-6.

## Execution Flow For `./mlp_mnist --epochs 3 --lr 0.01`

When you run:

```bash
./mlp_mnist --epochs 3 --lr 0.01
```

the program performs this exact sequence:

1. `main.mm` parses the command line.

   It sets:

   ```text
   epochs = 3
   initial_learning_rate = 0.01
   learning_rate_decay = 0.5
   learning_rate_decay_every = 3
   data_dir = data
   metallib_path = mlp_kernels.metallib
   train_limit = 0, meaning use all 60000 training samples
   test_limit = 0, meaning use all 10000 test samples
   ```

2. It builds the expected dataset paths:

   ```text
   data/train-images-idx3-ubyte
   data/train-labels-idx1-ubyte
   data/t10k-images-idx3-ubyte
   data/t10k-labels-idx1-ubyte
   ```

3. `mnist_loader.cpp` loads the training set and test set.

   Each image is converted from 784 bytes to 784 normalized floats. Each label
   remains an integer digit from `0` to `9`.

4. `main.mm` creates the model:

   ```cpp
   MLPMetal model(options.metallib_path, options.seed);
   ```

5. `mlp_metal.mm` initializes Metal.

   It creates the GPU device, command queue, loads `mlp_kernels.metallib`, and
   creates compute pipelines for every kernel in `mlp_kernels.metal`.

6. The model allocates GPU buffers.

   Buffers are created for:

   - Activations: input, hidden layers, and output logits.
   - Deltas: gradients flowing backward through layers.
   - Weights and bias.
   - Weight gradients and bias gradients.
   - Softmax probabilities.
   - Scalar loss.

7. The model initializes parameters.

   Weights are sampled with He initialization. Bias values start at zero.

8. Epoch 1 starts.

   Before training, the program creates a shuffled order of the 60000 training
   indices. Every epoch uses a new shuffled order, so SGD does not see MNIST in
   the same fixed sequence every time.

   For each training example in that shuffled order, `train_sample` runs one
   full forward/backward/update step.

9. For one image, the input vector is copied to the GPU input buffer.

   This image has 784 float values, one per pixel.

10. Forward propagation runs on GPU.

   The program launches these operations:

   ```text
   dense 784 -> 512
   ReLU
   dense 512 -> 256
   ReLU
   dense 256 -> 128
   ReLU
   dense 128 -> 64
   ReLU
   dense 64 -> 10
   ```

   The final result is 10 logits.

11. Softmax + Cross Entropy runs on GPU.

   The logits become probabilities and the loss is computed against the true
   label.

12. Backpropagation starts on GPU.

   The output error is:

   ```text
   softmax(logits) - one_hot(label)
   ```

13. The program walks backward through the layers.

   For each layer, it computes:

   ```text
   gradient with respect to previous activations
   gradient with respect to weights
   gradient with respect to bias
   ReLU derivative when moving through hidden layers
   ```

14. SGD updates run on GPU.

   Every weight and bias is updated with:

   ```text
   parameter = parameter - current_learning_rate * gradient
   ```

   For `./mlp_mnist --epochs 3 --lr 0.01`, the current learning rate is `0.01`
   for all three epochs because the default decay interval is 3. If you train
   for 6 epochs, epochs 1-3 use `0.01` and epochs 4-6 use `0.005`.

15. The command buffer finishes.

   CPU waits for the GPU to complete that sample, then reads the loss value.
   The loss is added to the epoch average.

16. Progress is printed every 1000 samples by default.

   Example:

   ```text
   sample 1000/60000 avg_loss=...
   ```

17. After 60000 samples, epoch 1 ends.

   The average loss for the epoch is printed.

18. Epochs 2 and 3 repeat the same process.

   The same training data is processed again, but the weights are no longer
   random and the sample order is shuffled again. They continue improving from
   the previous epoch.

19. After epoch 3, evaluation starts.

   For each test image, the model runs only forward propagation. It does not
   run backpropagation and does not update weights.

20. Prediction uses the largest output logit.

   The predicted digit is:

   ```text
   argmax(logits)
   ```

   Softmax is not required for this because the largest logit also corresponds
   to the largest softmax probability.

21. Accuracy is computed.

   The program counts how many predictions match the true labels:

   ```text
   accuracy = correct_predictions / total_test_samples
   ```

22. Example predictions are printed.

   This lets you inspect a few real labels and predicted labels.

In short, the command trains the MLP for 3 full passes over MNIST using shuffled
SGD with initial learning rate `0.01`, then evaluates the learned weights on
the test set.

## Dataset

Coloca estos archivos IDX sin comprimir en `data/`:

```text
data/train-images-idx3-ubyte
data/train-labels-idx1-ubyte
data/t10k-images-idx3-ubyte
data/t10k-labels-idx1-ubyte
```

Opcionalmente puedes descargarlos con:

```bash
python3 scripts/download_mnist.py
```

## Compilar en macOS

Requiere Xcode Command Line Tools.

Si `xcrun metal` muestra un error de Metal Toolchain faltante, instala el
componente desde Xcode:

```bash
xcodebuild -downloadComponent MetalToolchain
```

Con Makefile:

```bash
make
```

Comandos manuales equivalentes:

```bash
xcrun -sdk macosx metal -c shaders/mlp_kernels.metal -o mlp_kernels.air
xcrun -sdk macosx metallib mlp_kernels.air -o mlp_kernels.metallib
xcrun -sdk macosx clang++ -std=c++17 -O2 -Wall -Wextra -fobjc-arc -x objective-c++ src/*.cpp src/*.mm -framework Metal -framework Foundation -framework QuartzCore -o mlp_mnist
```

La opcion `-x objective-c++` es necesaria porque los archivos `.cpp` llaman la
API nativa Objective-C de Metal directamente. La logica principal sigue estando
en C++ y los kernels estan en Metal Shading Language.

## Entrenar y evaluar

Entrenar con todos los datos:

```bash
./mlp_mnist --data data --epochs 3 --lr 0.01
```

Por defecto, `--lr` es el learning rate inicial. El programa usa un schedule
por bloques:

```text
epochs 1-3: lr = 0.01
epochs 4-6: lr = 0.005
epochs 7-9: lr = 0.0025
```

Esto viene de:

```text
--lr-decay 0.5 --lr-decay-every 3
```

Puedes hacerlo mas lento o desactivarlo:

```bash
./mlp_mnist --epochs 6 --lr 0.01 --lr-decay 0.8 --lr-decay-every 2
./mlp_mnist --epochs 6 --lr 0.01 --lr-decay 1.0
```

Entrenar con dropout:

```bash
./mlp_mnist --data data --epochs 6 --lr 0.01 --dropout 0.1
```

Dropout suele necesitar mas epocas o un learning rate un poco menor. Para este
MLP, prueba primero `--dropout 0.1`; si ves overfitting fuerte, prueba `0.2`.
Valores altos como `0.5` pueden ser demasiado agresivos para esta red y este
entrenamiento muestra por muestra.

Entrenar con augmentation tipo `RandomAffine`:

```bash
./mlp_mnist --data data --epochs 8 --lr 0.01 --dropout 0.1 --augment
```

`--augment` aplica transformaciones aleatorias suaves solo durante
entrenamiento, antes de enviar cada imagen a la GPU:

```text
degrees = +/-10
translate = +/-10%
scale = 0.85 a 1.15
shear = +/-5
fill = normalized black
```

Es el equivalente en C++ del `RandomAffine` usado en el proyecto Python. Como
las imagenes ya estan normalizadas con `MNIST_MEAN=0.1307` y
`MNIST_STD=0.3081`, el relleno negro durante augmentation usa el valor
normalizado de negro.

Prueba rapida con pocos ejemplos:

```bash
./mlp_mnist --data data --epochs 1 --train-limit 1000 --test-limit 200 --progress 100
```

Opciones utiles:

```text
--epochs N
--lr VALUE
--lr-decay VALUE
--lr-decay-every N
--dropout VALUE
--augment
--train-limit N
--test-limit N
--examples N
--seed N
```

El programa muestra la perdida promedio por epoca, calcula accuracy final sobre
el conjunto de prueba y lista algunas predicciones con etiqueta real y
prediccion.

## Mejorar imagenes propias fuera de MNIST

MNIST es un dataset muy limpio: digitos centrados, 28x28, fondo oscuro, trazo
claro y poco ruido. Las fotos propias suelen tener perspectiva, sombras,
grosor distinto, varios digitos, margenes raros o contraste diferente. Para
mejorar predicciones fuera de MNIST:

- Usa una sola cifra por imagen. Este MLP no reconoce secuencias como `098`.
- Revisa siempre `--save-preprocessed`; esa imagen 28x28 es exactamente lo que
  ve el modelo.
- Dibuja el digito claro sobre fondo oscuro o deja que `--invert auto` lo
  convierta.
- Centra el digito y deja margen parecido a MNIST. El script ya recorta y
  centra, pero una foto demasiado inclinada o con varios trazos externos puede
  confundirlo.
- Entrena con `--dropout 0.1` o `--dropout 0.2` para reducir overfitting.
- Usa `--augment` para que MNIST tenga pequenas rotaciones, desplazamientos,
  cambios de escala y shear parecidos a fotos reales.
- Usa el learning-rate schedule integrado. Si `0.01` mejora rapido pero luego
  baja la accuracy de test, deja que decaiga con `--lr-decay 0.5
  --lr-decay-every 3` o prueba un decaimiento mas suave como `--lr-decay 0.8`.
- Guarda el mejor modelo por accuracy, no necesariamente el ultimo epoch.
- Si quieres aun mas robustez ante fotos propias, agrega mas augmentation al
  entrenamiento: cambios de grosor, ruido, contraste y brillo. Eso hace que el
  modelo vea ejemplos mas parecidos a tus imagenes reales.
- Considera una CNN si el objetivo deja de ser educativo. Un MLP funciona, pero
  una CNN aprende mejor patrones espaciales de imagenes.

## Guardar y cargar el modelo

Despues de entrenar, el programa guarda automaticamente los pesos en:

```text
models/mlp_mnist.bin
```

Por ejemplo:

```bash
./mlp_mnist --epochs 3 --lr 0.01
```

entrena el modelo, evalua el test set y guarda el archivo binario del modelo.

Puedes cambiar la ruta con `--save`:

```bash
./mlp_mnist --epochs 3 --lr 0.01 --save models/my_model.bin
```

Para cargar pesos ya entrenados:

```bash
./mlp_mnist --load models/mlp_mnist.bin --epochs 0 --test-limit 1000
```

`--epochs 0` significa que no se entrena de nuevo. Solo carga el modelo,
evalua y muestra predicciones de ejemplo.

El archivo guardado contiene:

- Identificador del formato.
- Version del formato.
- Arquitectura esperada `784 -> 512 -> 256 -> 128 -> 64 -> 10`.
- Pesos y bias de cada capa en `float32`.

## Probar imagenes propias

El modelo C++ espera exactamente el mismo formato que MNIST:

- 28x28 pixeles.
- Escala de grises.
- Digito claro sobre fondo oscuro.
- 784 valores `float` con normalizacion MNIST:

```text
x = ((pixel / 255.0) - 0.1307) / 0.3081
```

El script `scripts/preprocess_image.py` toma una imagen normal (`png`, `jpg`,
`webp`, `bmp`, `tiff`, etc.) o una carpeta de imagenes y crea archivos de texto
con esos 784 floats. El script esta adaptado del flujo de `predict.py` del
proyecto en Python, pero no usa PyTorch; escribe directamente los floats ya
normalizados para el modelo Metal.

El unico paquete Python necesario para este paso es Pillow:

```bash
pip install pillow
```

Ejemplo con una imagen:

```bash
python3 scripts/preprocess_image.py \
  --input ../MLP-ReconDigitos/testsImagenes/098.jpeg \
  --output data/custom_digit.txt \
  --save-preprocessed data/custom_digit_28x28.png
```

Ejemplo con una carpeta:

```bash
python scripts/preprocess_image.py \  
   --input images/testsImagenes \                                               
   --output images/ready \
   --save-preprocessed images/preprocessed
```

Ese comando genera un `.txt` por imagen en `data/custom_digits/` y una vista
previa 28x28 por imagen en `data/custom_digits_28x28/`. Para incluir
subcarpetas, agrega `--recursive`.

Si tu imagen tiene un digito oscuro sobre fondo claro, el modo automatico suele
invertirla. Tambien puedes forzarlo:

```bash
python3 scripts/preprocess_image.py --input my_digit.png --output data/my_digit.txt --invert yes
```

Luego predice usando el modelo guardado:

```bash
./mlp_mnist --load models/mlp_mnist.bin --epochs 0 --predict-vector data/custom_digit.txt
```

El programa imprime el digito predicho y una confianza calculada con softmax
sobre los logits.
