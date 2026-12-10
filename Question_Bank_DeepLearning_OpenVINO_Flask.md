# Deep Learning, OpenVINO, and Flask: 100-Question MCQ Bank

Use this question bank to review the concepts and implementation patterns covered in the repository. Questions are grouped by topic; the answer key is at the end so you can test yourself first.

## Deep Learning (Questions 1–40)

1. Which expression describes the output of a basic artificial neuron before its activation?
   - A. \(z = \mathbf{w}^{T}\mathbf{x} + b\)
   - B. \(z = \mathbf{w} + \mathbf{x} + b\)
   - C. \(z = \mathbf{w}^{T} + \mathbf{x}b\)
   - D. \(z = \mathbf{x}^{T}\mathbf{x}\)

2. What does the ReLU activation compute for an input \(z\)?
   - A. \(1/(1+e^{-z})\)
   - B. \(\max(0,z)\)
   - C. \(e^z/\sum_j e^{z_j}\)
   - D. \(z^2\)

3. Why can sigmoid activations slow learning in deep networks?
   - A. They always produce negative outputs.
   - B. They have no derivative.
   - C. Their gradients can become very small for large-magnitude inputs.
   - D. They require integer-valued inputs.

4. What is the primary purpose of softmax in a multiclass classifier?
   - A. Normalize image pixels to the range 0–255.
   - B. Remove all negative weights.
   - C. Compute the model's gradients.
   - D. Convert logits into a probability distribution over classes.

5. Which loss is commonly used for multiclass classification with one-hot labels?
   - A. Categorical cross-entropy
   - B. Mean absolute error
   - C. Hinge loss only
   - D. \(R^2\)

6. What is backpropagation used to compute?
   - A. The model's input dimensions
   - B. Gradients of the loss with respect to model parameters
   - C. The number of training examples
   - D. The class labels from raw features

7. In PyTorch, which operation calculates gradients from a scalar loss?
   - A. `optimizer.step()`
   - B. `model.eval()`
   - C. `loss.backward()`
   - D. `torch.save()`

8. In a typical PyTorch training iteration, which order is correct?
   - A. `step()` → `backward()` → `zero_grad()`
   - B. `eval()` → `step()` → `backward()`
   - C. `save()` → `zero_grad()` → prediction
   - D. `zero_grad()` → forward pass and loss → `backward()` → `step()`

9. Which pair of running statistics does Adam use to adapt parameter updates?
   - A. First and second moments of the gradients
   - B. Minimum and maximum weight
   - C. Training and validation accuracy
   - D. Mean and median of the labels

10. What is the main regularization effect of dropout during training?
   - A. It permanently removes input features from the dataset.
   - B. It randomly disables some activations, reducing co-adaptation.
   - C. It increases the number of labels.
   - D. It guarantees zero training error.

11. Why should a preprocessing scaler be fit only on the training split?
   - A. To ensure the scaler has more parameters
   - B. To avoid using floating-point values
   - C. To prevent information from the evaluation data leaking into training
   - D. To make the model deterministic

12. What is the main role of a mini-batch `DataLoader`?
   - A. Export the model to OpenVINO IR
   - B. Automatically choose the loss function
   - C. Convert labels into images
   - D. Provide batches of examples to the training loop

13. What does an MLP's dense layer do?
   - A. Applies a learned affine transformation to its inputs.
   - B. Sorts the input samples by label.
   - C. Applies a spatial max operation only.
   - D. Stores the validation set.

14. Why do neural networks need nonlinear activation functions between linear layers?
   - A. They reduce every output to an integer.
   - B. Without them, stacked linear layers still represent a linear transformation.
   - C. They replace the need for training data.
   - D. They prevent matrix multiplication.

15. What property makes a CNN well suited to image data?
   - A. It treats every pixel as an unrelated class.
   - B. It requires a recurrent state for each pixel.
   - C. It uses local receptive fields and shared convolutional filters.
   - D. It removes all spatial structure before feature extraction.

16. What is the benefit of weight sharing in a convolutional layer?
   - A. Every image receives a separately trained filter.
   - B. The network no longer needs an optimizer.
   - C. It makes the image dimensions dynamic.
   - D. The same filter can detect a feature at different spatial positions with fewer parameters.

17. Which statement about max pooling is correct?
   - A. It selects the maximum value in each pooling window and can reduce spatial dimensions.
   - B. It learns a separate weight for every input pixel.
   - C. It converts a sequence into token IDs.
   - D. It computes the cross-entropy loss.

18. For a convolution with input height 28, kernel size 3, padding 1, and stride 1, what is the output height?
   - A. 26
   - B. 28
   - C. 27
   - D. 30

19. Why is a flattening operation often used before a dense classifier head in a CNN?
   - A. To add a recurrent hidden state.
   - B. To normalize convolution weights.
   - C. To turn spatial feature maps into a vector for dense layers.
   - D. To convert logits to probabilities.

20. What does the hidden state in a vanilla RNN represent?
   - A. The fixed number of classes in the output.
   - B. The learning rate for each layer.
   - C. The image width after pooling.
   - D. A running representation that is updated as sequence elements are processed.

21. What is the purpose of an embedding layer for token IDs?
   - A. Map discrete token IDs to learned dense vectors.
   - B. Convert a model into a Flask route.
   - C. Pad every sequence with random labels.
   - D. Compute image convolutions.

22. What does Backpropagation Through Time (BPTT) do?
   - A. Measures inference latency in milliseconds.
   - B. Applies gradient computation through the unrolled steps of a recurrent network.
   - C. Converts floating-point weights to integers.
   - D. Splits a dataset into training and testing files.

23. What causes the vanishing-gradient problem in a vanilla RNN?
   - A. The model uses a softmax output.
   - B. The input sequence has padding.
   - C. Repeated gradient multiplications can shrink gradients across many time steps.
   - D. The hidden state is stored as a tensor.

24. Which LSTM gate controls how much previous cell-state information is retained?
   - A. Output gate
   - B. Input gate
   - C. Padding gate
   - D. Forget gate

25. Which equation best describes the LSTM cell-state update?
   - A. \(C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t\)
   - B. \(C_t = x_t + y_t\)
   - C. \(C_t = \operatorname{softmax}(h_t)\)
   - D. \(C_t = \max(0, C_{t-1})\)

26. What is a bidirectional LSTM designed to do?
   - A. Process two unrelated datasets with one optimizer.
   - B. Process a sequence in both forward and reverse directions.
   - C. Replace the input embedding with pooling.
   - D. Train only on the last sequence element.

27. During training, what does Batch Normalization use to normalize activations?
   - A. The class names
   - B. The model's serialized file size
   - C. The current mini-batch statistics
   - D. The number of convolution filters only

28. Why should dropout usually be disabled during evaluation?
   - A. Evaluation requires updating the model's weights.
   - B. Dropout changes the target labels.
   - C. It converts tensors to NumPy arrays.
   - D. Evaluation should use the full trained network rather than randomly dropping activations.

29. What is a key purpose of data augmentation such as random crops or flips?
   - A. Increase training diversity and encourage robust features.
   - B. Make the validation set part of the training set.
   - C. Reduce the number of output classes.
   - D. Replace the need for an evaluation set.

30. What does a learning-rate scheduler commonly do during training?
   - A. Shuffles the class names after each epoch.
   - B. Adjusts the learning rate over time to support optimization.
   - C. Changes the input tensor rank.
   - D. Converts a CNN to an RNN.

31. What is the purpose of saving the best validation checkpoint?
   - A. Save only the final batch of input data.
   - B. Prevent the training loss from being computed.
   - C. Preserve the model state that performed best on validation data.
   - D. Store the optimizer's source code.

32. What does `torch.inference_mode()` provide when running inference?
   - A. A context that computes and stores gradients.
   - B. A replacement for the model architecture.
   - C. Automatic model quantization.
   - D. An inference context that avoids autograd tracking overhead.

33. What is the purpose of calling `model.eval()` in PyTorch?
   - A. Put modules such as dropout and batch normalization into evaluation behavior.
   - B. Clear the model's learned parameters.
   - C. Start a new optimizer.
   - D. Convert the model to a dataset.

34. In TensorFlow, what does `tf.GradientTape` record?
   - A. Flask request headers.
   - B. Operations needed to calculate gradients.
   - C. OpenVINO device discovery results.
   - D. The dataset's filenames only.

35. What is a common purpose of decorating a TensorFlow function with `@tf.function`?
   - A. Turn it into a Flask blueprint.
   - B. Disable all gradient calculations.
   - C. Trace it into a graph for optimized execution.
   - D. Convert labels to JSON.

36. In Keras, which sequence is typical when using the high-level training API?
   - A. `predict()` followed by `compile()`
   - B. `evaluate()` followed by `build()` only
   - C. `save()` followed by `fit()`
   - D. `compile()` followed by `fit()`

37. What is a logit?
   - A. An unnormalized model score, often produced before softmax.
   - B. A validation-data filename.
   - C. A normalized image pixel.
   - D. A Flask status code.

38. For a single-label classification problem with \(C\) classes, how many output scores does a standard classifier head usually produce?
   - A. Exactly two, regardless of \(C\).
   - B. One score per class, for \(C\) scores.
   - C. One score for every training example.
   - D. No scores; only hidden states.

39. In the PyTorch image convention shown in the repository, what is the usual four-dimensional CNN input layout?
   - A. \((H, W, B, C)\)
   - B. \((C, B, W, H)\)
   - C. \((B, C, H, W)\)
   - D. \((B, H, W)\)

40. Why are variable-length text sequences often padded before batching?





## OpenVINO (Questions 41–70)
   - A. To make all words share the same token ID.
   - B. To remove the embedding layer.
   - C. To avoid calculating a loss.
   - D. To give sequences in a batch a common tensor length.

41. Which operation is performed during training but not during ordinary forward-only inference?
   - A. Updating model weights with backpropagation
   - B. Producing predictions from a trained model
   - C. Loading an input tensor
   - D. Selecting an output tensor

42. In OpenVINO IR, what does the `.xml` file primarily describe?
   - A. The complete Flask configuration
   - B. The model graph structure and operation information
   - C. The calibration dataset labels
   - D. The inference server's access logs

43. What does the `.bin` file in a typical OpenVINO IR pair contain?
   - A. Python source code for the model
   - B. HTTP responses from the service
   - C. Model weights and related binary data
   - D. Only the graph's operation names

44. What is one advantage of converting a framework model to an intermediate representation?
   - A. It automatically improves the model's validation accuracy.
   - B. It removes the need to provide input data.
   - C. It converts every model into a decision tree.
   - D. It decouples deployment from the original training framework runtime.

45. What is the role of `ov.Core()`?
   - A. Create the OpenVINO runtime core used to inspect devices and compile models.
   - B. Train a PyTorch neural network.
   - C. Start a Flask development server.
   - D. Create an NNCF calibration dataset.

46. What does compiling a model for a device accomplish?
   - A. Retrain the model using labeled data.
   - B. Prepare the model for execution by the selected OpenVINO device/plugin.
   - C. Export all Flask routes to JSON.
   - D. Calculate the validation split.

47. What is constant folding?
   - A. Replacing every weight with zero.
   - B. Repeating each input sample until the batch is full.
   - C. Evaluating constant parts of a graph ahead of runtime.
   - D. Folding model files into a ZIP archive.

48. Why can fusing convolution, batch normalization, and activation operations improve inference?
   - A. It adds additional training epochs.
   - B. It increases the number of HTTP requests.
   - C. It guarantees identical performance on every device.
   - D. It can reduce intermediate memory traffic and kernel launches.

49. What is a benefit of using `PrePostProcessor` for model I/O handling?
   - A. Preprocessing and layout/type conversions can be incorporated into the inference graph.
   - B. It replaces the model's learned weights.
   - C. It performs Flask authentication.
   - D. It turns inference into training.

50. Which OpenVINO type represents dimensions that may vary within specified bounds?
   - A. `ov.FixedLabel`
   - B. `ov.PartialShape`
   - C. `ov.ModelWeight`
   - D. `ov.StaticTensor`

51. What does the NCHW layout stand for?
   - A. Names, classes, height, weights
   - B. Nodes, channels, hops, windows
   - C. Batch, channels, height, width
   - D. Normalization, convolution, height, width

52. What does the NHWC layout stand for?
   - A. Batch, channels, height, width
   - B. Nodes, height, weights, classes
   - C. Names, hidden units, weights, channels
   - D. Batch, height, width, channels

53. What is a key difference between synchronous `infer()` and `AsyncInferQueue`?
   - A. `infer()` blocks for a result, while the queue supports asynchronous request dispatch.
   - B. `infer()` trains the model, while the queue exports it.
   - C. The queue only works with XML files.
   - D. Synchronous inference requires a Flask application.

54. When is an asynchronous inference queue especially useful?
   - A. When a model has no inputs.
   - B. When overlapping inference requests with input preparation or other work can improve device utilization.
   - C. When training labels must be generated.
   - D. When converting a CSV file to JSON.

55. Which performance hint prioritizes minimizing per-request delay?
   - A. `THROUGHPUT`
   - B. `CUMULATIVE_THROUGHPUT`
   - C. `LATENCY`
   - D. `ACCURACY`

56. Which performance hint is intended to maximize processing rate across requests?
   - A. `LATENCY`
   - B. `STATIC_SHAPE`
   - C. `SERIALIZATION`
   - D. `THROUGHPUT`

57. Why configure an OpenVINO model cache directory?
   - A. Reuse compiled model artifacts and reduce repeated compilation work.
   - B. Store incoming Flask passwords.
   - C. Save ground-truth labels during inference.
   - D. Change the model's architecture.

58. What is the general purpose of the `AUTO` device selection mode?
   - A. Force every operation onto the CPU.
   - B. Let OpenVINO select a suitable available device for execution.
   - C. Partition every operator manually.
   - D. Automatically retrain the model.

59. What is the general purpose of `MULTI` device execution?
   - A. Convert multiple models into a single label.
   - B. Run only one request at a time on the CPU.
   - C. Use multiple devices to improve aggregate throughput.
   - D. Apply image preprocessing on the client.

60. What is the general purpose of `HETERO` execution?
   - A. Run the same model only on two CPUs.
   - B. Change an image's color space.
   - C. Create an HTTP reverse proxy.
   - D. Place supported portions of a graph on different devices, with fallback for other operations.

61. What kind of data is typically used to calibrate post-training quantization?
   - A. Representative samples of model inputs
   - B. Only the model's source code
   - C. Flask request logs with no model inputs
   - D. Random class names without input tensors

62. What is the role of NNCF in the repository's OpenVINO workflow?
   - A. Serve Flask routes using Gunicorn.
   - B. Support model compression techniques such as post-training quantization.
   - C. Create recurrent hidden states.
   - D. Load Jupyter notebook cells.

63. What is a common benefit of quantizing FP32 weights to INT8?
   - A. Guaranteed higher model accuracy.
   - B. Elimination of the need for calibration.
   - C. Reduced model size and potential inference speed improvements on suitable hardware.
   - D. Automatic conversion of labels into features.

64. What should be checked after quantizing a model?
   - A. Only the XML file's line count.
   - B. The number of Flask blueprints.
   - C. Whether training accuracy is exactly 100%.
   - D. Accuracy or task-metric retention as well as performance.

65. What is `benchmark_app` used for?
   - A. Measuring model inference performance with OpenVINO.
   - B. Training a sentiment model.
   - C. Testing Flask JSON validation.
   - D. Generating class labels for a dataset.

66. In the Roofline model, attainable performance is bounded by which two quantities?
   - A. Number of model layers and number of labels
   - B. Peak compute performance and operational intensity times memory bandwidth
   - C. Training accuracy and validation accuracy
   - D. Disk capacity and network latency

67. How is operational intensity commonly defined in the Roofline model?
   - A. Model parameters per training epoch
   - B. Images per HTTP request
   - C. Floating-point operations per byte transferred from memory
   - D. Bytes per output class

68. What characterizes a memory-bound workload?
   - A. Its performance is limited only by the number of labels.
   - B. It never uses model weights.
   - C. It can only run on a GPU.
   - D. Its performance is limited primarily by data movement and memory bandwidth.

69. Why can asynchronous requests and multiple streams improve throughput?
   - A. They can keep available compute resources busy while other requests wait or prepare data.
   - B. They reduce the number of model outputs to zero.
   - C. They eliminate all memory transfers.
   - D. They force every request to run sequentially.

70. In a production inference service, what is the purpose of an SLA gate and fallback?





## Flask and Model Serving (Questions 71–100)
   - A. Automatically change all input labels.
   - B. Detect when service targets are not met and provide a defined recovery path.
   - C. Guarantee that every model prediction is correct.
   - D. Skip health checks during deployment.

71. What is the main benefit of Flask's application factory pattern?
   - A. It trains the model whenever a request arrives.
   - B. It replaces all HTTP methods with Python functions.
   - C. It creates configured app instances without relying on one global app setup.
   - D. It disables testing.

72. What is a Flask `Blueprint` commonly used for?
   - A. Serializing PyTorch weights.
   - B. Normalizing image pixels.
   - C. Measuring model accuracy.
   - D. Grouping related routes into reusable components.

73. Why does the repository load models at application startup rather than on every request?
   - A. Avoid repeated disk I/O, loading time, and memory churn per request.
   - B. Ensure every request retrains the model.
   - C. Make route definitions dynamic.
   - D. Disable readiness checks.

74. What is the purpose of warming up a model after loading?
   - A. Update model weights with production labels.
   - B. Run initial inference so startup/runtime initialization costs are paid before normal traffic.
   - C. Start the Flask debugger.
   - D. Convert every request to multipart data.

75. Why verify a model artifact's SHA-256 digest against metadata?
   - A. Estimate the model's prediction confidence.
   - B. Calculate the server's request rate.
   - C. Check that the artifact matches its expected integrity value.
   - D. Convert the artifact into a TensorFlow model.

76. What does `torch.inference_mode()` help ensure for PyTorch inference in the Flask app?
   - A. The model is retrained for each client.
   - B. The input is automatically authenticated.
   - C. Flask routes are loaded from the model.
   - D. Gradient tracking is disabled during prediction.

77. In this repository's health-check design, what does readiness indicate?
   - A. Whether the service and its required model artifacts are ready to handle requests.
   - B. Whether the server has received any request ever.
   - C. Whether the model's training accuracy is 100%.
   - D. Whether the client is using JSON.

78. When should an API return a validation error for tabular JSON?
   - A. Whenever a request contains a valid feature.
   - B. When required features are missing, malformed, or invalid.
   - C. Only when the model returns a prediction.
   - D. When a health endpoint is requested.

79. Why does the repository specifically guard against booleans in numeric feature input?
   - A. JSON does not support booleans.
   - B. Booleans cannot be sent over HTTP.
   - C. In Python, booleans behave like integers and can pass naïve numeric checks.
   - D. Flask converts every boolean to a file.

80. Why should `NaN` and infinity values be rejected during input validation?
   - A. They are required for every classifier.
   - B. They are valid HTTP status codes.
   - C. They are equivalent to missing route definitions.
   - D. They are non-finite values that can break or undermine downstream model processing.

81. Why may NumPy scalar outputs need conversion before returning JSON?
   - A. Standard JSON encoders may not serialize NumPy scalar types directly.
   - B. NumPy scalars cannot represent numbers.
   - C. Flask responses cannot contain strings.
   - D. JSON requires all predictions to be images.

82. Which content type is commonly used to submit an uploaded image in a Flask form?
   - A. `application/xml`
   - B. `multipart/form-data`
   - C. `text/plain` only
   - D. `application/javascript`

83. What do request-size and image-pixel limits help defend against?
   - A. Incorrect learning-rate schedules
   - B. Model quantization errors
   - C. Excessive memory use, including oversized uploads and decompression bombs
   - D. Duplicate route names only

84. What is `app.test_client()` useful for?
   - A. Training the model through HTTP.
   - B. Uploading model files to OpenVINO.
   - C. Creating a production database.
   - D. Testing Flask routes and responses without starting a live external server.

85. Why should Flask's built-in development server not be used as the production serving strategy?
   - A. It is intended for development and lacks the deployment characteristics of a production WSGI server.
   - B. It cannot define routes.
   - C. It only accepts XML files.
   - D. It automatically quantizes the model.

86. Which server in the repository is a pure-Python, cross-platform WSGI option?
   - A. Nginx
   - B. Waitress
   - C. NNCF
   - D. `benchmark_app`

87. Which description best matches Gunicorn's worker model?
   - A. A model quantizer that uses multiple GPUs.
   - B. A Flask blueprint for image uploads.
   - C. A pre-fork WSGI server that can run multiple worker processes.
   - D. A synchronous-only HTTP client.

88. What is a possible benefit of Gunicorn's `--preload` option for model-serving workers?
   - A. Reload the model on every request.
   - B. Disable worker processes.
   - C. Force the model to run on a GPU.
   - D. Load the app before forking so copy-on-write can reduce duplicated memory.

89. Why might an API return HTTP `202 Accepted` for a long-running job?
   - A. The job was accepted for asynchronous processing and is not necessarily complete yet.
   - B. The input JSON is malformed.
   - C. The requested route does not exist.
   - D. The server has completed the prediction synchronously.

90. How does a client typically retrieve the status of an accepted background job?
   - A. Resend the model's training dataset.
   - B. Poll a job-status endpoint using the returned job identifier.
   - C. Restart the Flask app.
   - D. Read the server's in-memory model weights.

91. What is the purpose of an `X-Request-ID` response header?
   - A. Identify the model's output class.
   - B. Store the client's password.
   - C. Correlate a particular request across responses, logs, and diagnostics.
   - D. Indicate the model's tensor layout.

92. What does the `/metrics` endpoint expose in this repository?
   - A. The complete training dataset.
   - B. The model's private weights as JSON.
   - C. A list of installed Python packages only.
   - D. Prometheus-compatible request and inference-latency metrics.

93. What does Population Stability Index (PSI) help measure?
   - A. Distribution shift between a reference population and live inputs.
   - B. The number of Flask routes.
   - C. The model's serialized file checksum.
   - D. The number of optimizer updates.

94. What does a two-sample Kolmogorov–Smirnov test compare?
   - A. Whether two Flask routes share a URL.
   - B. Whether two samples may come from different distributions.
   - C. Whether a model file is compressed.
   - D. Whether two HTTP requests use the same method.

95. What is a canary rollout?
   - A. Replace all production instances at once with no monitoring.
   - B. Retrain the model with every request.
   - C. Gradually expose a new version to a limited portion of traffic before wider rollout.
   - D. Route every request to the development server.

96. What is the primary idea behind a blue-green deployment?
   - A. Run model training and inference in the same request.
   - B. Deploy only on devices with blue indicators.
   - C. Randomly choose a route for every request.
   - D. Maintain separate old and new environments and switch traffic between them.

97. What is the benefit of an LRU prediction cache?
   - A. Reuse recent results and evict least-recently-used entries when capacity is reached.
   - B. Store every request permanently without limits.
   - C. Replace input validation.
   - D. Convert synchronous jobs into training jobs.

98. Why should applications avoid loading untrusted `joblib` or pickle artifacts?
   - A. They cannot store numeric model parameters.
   - B. Deserialization can execute malicious code.
   - C. They are always larger than XML files.
   - D. Flask cannot read binary files.

99. What is a common role of Nginx in front of a Flask WSGI server?
   - A. Train the model in the background.
   - B. Replace model input validation.
   - C. Act as a reverse proxy and handle front-end HTTP responsibilities.
   - D. Perform PyTorch backpropagation.

100. Why can multiple Waitress threads help serve inference requests?
   - A. Threads guarantee linear speedup for every workload.
   - B. Threads eliminate the need for model synchronization.
   - C. Each thread automatically receives a different model architecture.
   - D. Requests can be handled concurrently, and numerical libraries may release Python's GIL during native computation.

## Answer Key

| Questions | Answers |
|:---|:---|
| 1–10 | 1 A, 2 B, 3 C, 4 D, 5 A, 6 B, 7 C, 8 D, 9 A, 10 B |
| 11–20 | 11 C, 12 D, 13 A, 14 B, 15 C, 16 D, 17 A, 18 B, 19 C, 20 D |
| 21–30 | 21 A, 22 B, 23 C, 24 D, 25 A, 26 B, 27 C, 28 D, 29 A, 30 B |
| 31–40 | 31 C, 32 D, 33 A, 34 B, 35 C, 36 D, 37 A, 38 B, 39 C, 40 D |
| 41–50 | 41 A, 42 B, 43 C, 44 D, 45 A, 46 B, 47 C, 48 D, 49 A, 50 B |
| 51–60 | 51 C, 52 D, 53 A, 54 B, 55 C, 56 D, 57 A, 58 B, 59 C, 60 D |
| 61–70 | 61 A, 62 B, 63 C, 64 D, 65 A, 66 B, 67 C, 68 D, 69 A, 70 B |
| 71–80 | 71 C, 72 D, 73 A, 74 B, 75 C, 76 D, 77 A, 78 B, 79 C, 80 D |
| 81–90 | 81 A, 82 B, 83 C, 84 D, 85 A, 86 B, 87 C, 88 D, 89 A, 90 B |
| 91–100 | 91 C, 92 D, 93 A, 94 B, 95 C, 96 D, 97 A, 98 B, 99 C, 100 D |

## Repository Sources

- Deep learning: [`NeuralNetworks_PyTorch.ipynb`](./NeuralNetworks_PyTorch.ipynb), [`NeuralNetworks_TensorFlow.ipynb`](./NeuralNetworks_TensorFlow.ipynb), and [Deep Learning & Neural Networks in the repository guide](./Readme.md#part-iv-deep-learning--neural-networks)
- OpenVINO: [`OpenVINO_Learning_and_MCQ_Preparation.ipynb`](./OpenVINO_Learning_and_MCQ_Preparation.ipynb), [`OpenVINO_Inference_Deployment.ipynb`](./OpenVINO_Inference_Deployment.ipynb), and [OpenVINO in the repository guide](./Readme.md#part-v-high-performance-inference--edge-deployment-openvino)
- Flask: [`Flask_ML_DL_Deployment_Learning_and_MCQ_Preparation.ipynb`](./Flask_ML_DL_Deployment_Learning_and_MCQ_Preparation.ipynb), [`app.py`](./app.py), and [Flask serving in the repository guide](./Readme.md#part-vi-production-ml--dl-model-serving-flask-wsgi--observability)
