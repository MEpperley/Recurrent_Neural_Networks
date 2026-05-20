# Recurrent_Neural_Networks
Recurrent Neural Networks: Implementation and Explanation using Python

## Summary

## Recurrent Neural Networks: Implementation and Explanation

### Introduction to Recurrent Neural Networks

Recurrent Neural Networks (RNNs) are neural architectures designed to handle sequential dependencies by retaining information from previous inputs through internal memory states (GeeksforGeeks, 2026). By maintaining a hidden state that is updated at each time step, they allow past information to influence future predictions. This makes them effective for tasks such as language modeling, time-series forecasting, and speech recognition (Goodfellow et al., 2016). However, standard RNNs struggle to learn long-range dependencies due to instability in gradient propagation, particularly the vanishing and exploding gradient problem (Bengio et al., 1994; Lipton et al., 2015). This implementation follows the character-level RNN approach described in Chapter 9 of Dive into Deep Learning (Zhang et al., 2023).

### Dataset Loading (TinyShakespeare)

The implementation begins by loading the TinyShakespeare dataset, a widely used benchmark for character-level sequence modeling (Zhang et al., 2023). The dataset is downloaded as raw text using a URL request and stored as a continuous string. The total number of characters is printed to confirm successful loading is complete.

### Vocabulary Construction and Encoding

A character-level vocabulary is built by extracting all unique characters from the dataset and sorting them. Each character is then mapped to a unique integer index, and a reverse mapping is also created for decoding predictions back into text. To enable numerical processing by the neural network the full dataset is then encoded into a tensor of integer token IDs.

### Model Architecture (RNN + Linear Layer)

The model consists of a single-layer RNN followed by a fully connected linear layer. At each time step, input tokens are converted into one-hot vectors dimensionality equal to the vocabulary size. Although no activation function is explicitly written, the internal RNN module applies nonlinear transformations. The resulting hidden states are passed through a linear layer that produces logits over the vocabulary. These logits are optimized using cross-entropy loss, which internally applies softmax normalization during training (Goodfellow et al., 2016).

### Data Batching and Sequence Preparation

Training data is constructed using a custom batching function that reshapes the dataset into continuous streams. Random subsequences are sampled to create input-target pairs, where the target sequence is shifted by one character. This enables next-character prediction learning and follows standard sequence modeling practices (Zhang et al., 2023).

### Training Procedure

The model is trained using stochastic gradient descent (SGD). For each batch, gradients are reset, and the hidden state is detached to implement truncated backpropagation through time. This prevents gradients from propagating indefinitely across batches and improves computational stability. Backpropagation through time is applied to compute gradients, and parameters are updated using SGD. The training process accumulates loss over multiple epochs to monitor learning progress.

### Gradient Stability Techniques

A key challenge in training RNNs is unstable gradient propagation over long sequences. Gradients may vanish or explode during backpropagation through time (Bengio et al., 1994). To address this, gradient clipping is applied by rescaling gradients when their norm exceeds a threshold of 1.0. This stabilizes training and prevents divergence.

### Text Generation (Inference Phase)

During inference, gradient computation is disabled using torch.no_grad() to reduce memory usage and improve efficiency. Given a prefix, the model encodes each character, updates its hidden state, and generates new characters sequentially.
At each step, the most likely character is selected using greedy decoding (argmax) and fed back into the model as input. This autoregressive process allows the model to generate extended text sequences resembling Shakespearean style, although it remains limited in capturing long-term structure.

### Conclusion

This implementation demonstrates the fundamental mechanics of RNN-based sequence modeling, including character encoding, recurrent hidden state updates, training via cross-entropy loss, and autoregressive text generation. While vanilla RNNs are limited in handling long-range dependencies due to gradient instability (Bengio et al., 1994; Lipton et al., 2015), they provide an important conceptual foundation for understanding sequential learning. More advanced architectures such as Long Short-Term Memory (LSTM) networks address these limitations and build upon the same core principles (Zhang et al., 2023).

## References

Bengio, Y., Simard, P., & Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. IEEE Transactions on Neural Networks, 5(2), 157–166. https://doi.org/10.1109/72.279181

GeeksforGeeks. (2026, April 14). Introduction to recurrent neural networks. https://www.geeksforgeeks.org/machine-learning/introduction-to-recurrent-neural-network/

Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep learning. MIT Press.

Lipton, Z. C., Berkowitz, J., & Elkan, C. (2015). A critical review of recurrent neural networks for sequence learning. arXiv preprint arXiv:1506.00019.

Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). Dive into deep learning (1st ed.). Cambridge University Press.

