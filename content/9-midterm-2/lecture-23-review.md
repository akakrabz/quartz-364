---
title: "Lecture 23: the Midterm 2 review, as given in class"
description: "The last class before the Fall 2026 Midterm 2 (Thu Nov 12, 2026), from the recording and the review notebook: what was said about the exam (scope, the past exam named as closest, what the note sheet held, how much code to expect), the 40 learning objectives the lecturer said he writes exams from, each mapped to its page on this site, and the points made while reviewing PyTorch classes, Transformers and CNNs, with the two questions students asked."
tags: [exam, midterm-2]
aliases: ["Lecture 23", "L23", "Midterm 2 review lecture", "review lecture", "learning objectives for Midterm 2"]
---

*Lecture 23 · Thu Nov 12, 2026, the last class before the Fall 2026 Midterm 2 (Tue Nov 17) · from the class recording and the notebook `py-complete/Lecture23/L23_Midterm_2_Review.ipynb` · nothing new is taught here: it reviews Lectures 10–11 and 14–21 · back to [[9-midterm-2/index|Midterm 2]]*

> [!abstract] In one breath
> About ten minutes on the exam itself, then a review steered by a show of hands. He covered the **PyTorch classes** first, then **Transformers** and **CNNs**, which the class asked for most; **MLPs and RNNs were not reached** and are in the notebook only. The notebook is a study guide: for each block of lectures it lists the **learning objectives**, and he said those lists are what he writes an exam from. They are [[#the-learning-objectives-as-a-checklist|below]], each with the page that covers it.

## What he said about the exam

*Said five days before the Fall 2026 Midterm 2. Together with what was announced on Nov 10, it is also in the [[9-midterm-2/index#fall-2026-what-was-announced|record on the Midterm 2 page]].*

- **Scope, confirmed.** Lectures 10 and 11 (modules, optimizers, datasets, dataloaders), then Lecture 14 (multilayer perceptrons) through Lecture 21 (the end of Transformers). On Tuesday's Lecture 22: "you don't need to worry about lecture 22".
- **An exam announcement went out by email** the night before (Nov 11). The email is not in the course folder; the points below are what he repeated in class.
- **All homework solutions were visible by then.** For the coding exercises, he said, the parts that only show results mattered less for the exam; the discussions and conclusions were worth re-reading, and the questions with objective answers worth redoing.
- **Four past exams for practice, with a skip list.** The skipped parts were, in his words, really two concepts that the Fall 2026 course did not cover: clustering and generative modeling. Problem 6 on both Spring exams is clustering. "The bulk of every exam is still available for you to study." See [[9-midterm-2/skipped-topics|skipped topics]].
- **[[9-midterm-2/fall-2025|Fall 2025]] was named as the closest match.** He called it "perfectly calibrated" for the content the class was responsible for, and the structure most likely to match the coming exam.
- **A note sheet would be provided**, and he showed it. On it: how to create a fully connected layer and a 2D convolutional layer, how to compute an output shape, the receptive-field size, the LSTM and GRU equations, the kinds of attention, positional encoding, and the diagram of the whole Transformer. Many of these, he said, would not be needed. "Please don't memorize LSTM equations."
- **Additions to the note sheet could be requested.** If something would take a lot of effort to memorize and was not on it, the class was to tell him: there was space left.
- **The Transformer figure from the paper would be given** on the exam. He pointed out its use: it shows the order in which the operations are applied.
- **How much code.** The Spring exams were written by another instructor, who likes longer pieces of code. He does not, because they are hard to grade. If he asked for code it would probably be "in pieces and subparts": debugging, deciding whether something works, or writing part of a function.
- **Exams are written from the learning objectives.** "This is what I'm looking at" when writing an exam. Past exams and homework are checked only so that a question is neither a copy nor far from what the class has seen. He added that some objectives were never clearly tested by a homework, so his advice was to read the lists and ask of each one whether you can do it.
- **Composition:** the same guidance as for Midterm 1.

> [!exam] Things he ruled out or pointed to
> - "Please don't read into anything I'm saying." A pause was not a hint; he was covering everything the class was responsible for.
> - He would not ask for the title of the Transformer paper.
> - The exact choice of batch size could not be tested ("No, of course not"): it is found by experiment.
> - For the size of a convolution's output he wanted the formula with stride, padding and kernel size used. Dilation and groups, which came up in the CNN lectures given by the TA, are not in that formula, and he "would prefer to just stick to this equation".
> - He recommended one practice problem by name: the masked self-attention problem on last fall's exam, which gives a different formulation that looks reasonable and asks whether it works. That is [[9-midterm-2/fall-2025#problem-4--attention-15-pts|Fall 2025 Problem 4]].

> [!trap] Two slips in what was shown
> - He said the Yahoo Answers question classifier was "Homework 7". In Fall 2026 it is the last part of **Homework 6**; there was no Homework 7 before the exam.
> - The lecture numbers inside the notebook's text are carried over from Fall 2025 and are off. The section headings are right, and he said he would fix the text and upload the notebook again.

## The learning objectives, as a checklist

Copied from the review notebook, one table per block of lectures. Cover the right column and ask whether you could do the left one on paper.

### Lectures 10–11: modules, optimizers, datasets, dataloaders

| You should be able to | Page |
|---|---|
| Identify the necessary methods and attributes of an `nn.Module` | [[4-pytorch-training/nn-module\|nn.Module]] |
| Implement an `nn.Module` for a given parametric model | [[4-pytorch-training/nn-module\|nn.Module]] · [[9-midterm-2/review-pytorch-modules\|review]] |
| Initialize a PyTorch optimizer for a model described by an `nn.Module` | [[4-pytorch-training/optimizers\|Optimizers]] |
| State the key steps for using an optimizer in a basic training loop with backpropagation | [[4-pytorch-training/training-loop\|The training loop]] |
| Describe the differences between the training, validation and testing sets | [[4-pytorch-training/experimental-setup\|Experimental setup]] |
| Create a `Dataset` class from available data, and state its necessary methods and attributes | [[4-pytorch-training/datasets-and-dataloaders\|Datasets and DataLoaders]] |
| Use `DataLoader` in a training loop, and say how `Dataset` and `DataLoader` are related | [[4-pytorch-training/datasets-and-dataloaders\|Datasets and DataLoaders]] |

### Lecture 14: multilayer perceptrons

| You should be able to | Page |
|---|---|
| Use `nn.Linear` to implement MLP models | [[5-deep-networks/multilayer-perceptrons\|Multilayer perceptrons]] |
| Explain how non-linear activation functions allow more complex multi-layer models | [[5-deep-networks/activation-functions\|Activation functions]] |
| Describe how an MLP is built and how it represents intermediate features | [[5-deep-networks/multilayer-perceptrons\|Multilayer perceptrons]] |
| Create an MLP in PyTorch and train it on a given dataset | [[5-deep-networks/multilayer-perceptrons\|Multilayer perceptrons]] · [[4-pytorch-training/training-loop\|The training loop]] |

### Lectures 15–16: convolutional neural networks

| You should be able to | Page |
|---|---|
| Compare CNNs and MLPs | [[5-deep-networks/convolution\|Convolution]] · [[9-midterm-2/review-choosing-models\|choosing a model]] |
| Describe the parameters of a convolutional layer, including stride, padding and kernel size | [[5-deep-networks/convolutional-layers\|Convolutional layers]] |
| Explain the advantages of CNNs in number of parameters and in use of spatial information | [[5-deep-networks/convolution\|Convolution]] · [[5-deep-networks/convolutional-layers\|Convolutional layers]] |
| Compute the receptive field of a layer and explain why it matters | [[5-deep-networks/convolutional-layers\|Convolutional layers]] · [[9-midterm-2/review-sizes-and-parameters\|sizes and parameters]] |
| Explain how fully convolutional networks remove the need for fully connected layers and allow richer problems than classifying a whole image | [[5-deep-networks/fully-convolutional-networks\|Fully convolutional networks]] · [[5-deep-networks/semantic-segmentation\|Semantic segmentation]] |
| Give examples of valid image augmentations | [[5-deep-networks/data-augmentation\|Data augmentation]] |
| Explain the role of augmentations, batch norm and dropout in training CNNs | [[5-deep-networks/data-augmentation\|Data augmentation]] · [[5-deep-networks/batch-normalization\|Batch normalization]] · [[5-deep-networks/dropout\|Dropout]] |

### Lectures 17–18: recurrent networks, embeddings, tokenization, sequence-to-sequence

The notebook counts the lecture on words, tokenization and vocabulary with the RNN block. On the course website and on [[lectures|this site's lecture map]] it is the first Transformers lecture.

| You should be able to | Page |
|---|---|
| Explain how RNNs and CNNs differ | [[5-deep-networks/recurrent-neural-networks\|Recurrent neural networks]] · [[9-midterm-2/review-choosing-models\|choosing a model]] |
| Explain how the hidden state is passed through an RNN, including bidirectional and stacked RNNs | [[5-deep-networks/recurrent-neural-networks\|Recurrent neural networks]] · [[5-deep-networks/bidirectional-and-stacked-rnns\|Bidirectional and stacked RNNs]] |
| Implement a basic custom RNN, and use `nn.RNN`, `nn.LSTM` and `nn.GRU` | [[5-deep-networks/lstm-and-gru\|LSTM and GRU]] · [[9-midterm-2/review-recurrent-networks\|review]] |
| Explain how text can be represented other than by one-hot encoding | [[7-transformers/text-encodings-and-embeddings\|Text encodings and embeddings]] |
| Explain how a model learns embeddings by backpropagation, and use `nn.Embedding` | [[7-transformers/text-encodings-and-embeddings\|Text encodings and embeddings]] |
| Define tokenization, tokens and vocabulary | [[7-transformers/tokenization\|Tokenization and vocabulary]] |
| Discuss the trade-off between token size and informativeness on one side and vocabulary size on the other | [[7-transformers/tokenization\|Tokenization and vocabulary]] |
| Apply RNN models to sentiment analysis of sentences or paragraphs | [[7-transformers/tokenization\|Tokenization and vocabulary]] · [[5-deep-networks/recurrent-neural-networks\|Recurrent neural networks]] |
| Say what defines a sequence transduction task, with machine translation as the example | [[7-transformers/sequence-to-sequence-rnns\|Sequence-to-sequence RNNs]] |
| Apply sequence-to-sequence RNN models to machine translation | [[7-transformers/sequence-to-sequence-rnns\|Sequence-to-sequence RNNs]] |
| Explain the limits of RNNs for sequence transduction: efficient computation and modeling over time | [[7-transformers/sequence-to-sequence-rnns\|Sequence-to-sequence RNNs]] · [[7-transformers/transformer-architecture\|Transformer architecture]] |

### Lectures 19–21: Transformers

| You should be able to | Page |
|---|---|
| Give the mathematical formulation of self-attention and the intuition for it | [[7-transformers/attention\|Attention]] |
| Explain how self-attention, cross-attention and masked self-attention differ | [[7-transformers/attention\|Attention]] · [[9-midterm-2/review-attention-and-transformers\|review]] |
| Discuss how the Transformer improves on the sequence-to-sequence RNN | [[7-transformers/transformer-architecture\|Transformer architecture]] |
| Implement each block of the original Transformer in PyTorch | [[7-transformers/transformer-architecture\|Transformer architecture]] · [[7-transformers/layer-norm-and-feed-forward\|LayerNorm and FFN]] |
| Explain the role of skip connections and of the position-wise feed-forward network | [[7-transformers/layer-norm-and-feed-forward\|LayerNorm and FFN]] |
| Explain why Transformers need positional encoding, and give an example scheme | [[7-transformers/positional-encoding\|Positional encoding]] |
| Explain how single-head and multi-head attention differ, and why multi-head is used | [[7-transformers/multi-head-attention\|Multi-head attention]] |
| Implement a Transformer for a task with `nn.TransformerEncoderLayer` and `nn.TransformerDecoderLayer` | [[7-transformers/pytorch-transformer-layers\|PyTorch's Transformer layers]] |
| Apply Transformer models to text classification | [[7-transformers/text-classification-with-transformers\|Text classification]] |
| Explain what the `<CLS>` token is for in classification and similar tasks | [[7-transformers/text-classification-with-transformers\|Text classification]] |
| Implement a Vision Transformer, and explain how image patches are turned into tokens | [[7-transformers/vision-transformer\|Vision Transformer]] |

## How the class went

He offered four blocks after the PyTorch classes and asked for hands on each. **CNNs and Transformers** got the most, then RNNs, then MLPs. He started with Transformers, went on to CNNs, and time ran out there.

| Block | Reviewed in class? | In the notebook |
|---|---|---|
| PyTorch classes (Lectures 10–11) | yes, first | yes |
| Transformers (Lectures 19–21) | yes, at length | yes |
| CNNs (Lectures 15–16) | yes | yes |
| MLPs (Lecture 14) | no | yes: the definition, the stacked formula, four activation functions |
| RNNs (Lectures 17–18) | only through the comparison with Transformers | yes: basic, bidirectional and stacked RNNs, LSTM and GRU, embeddings, tokenization, sequence-to-sequence |

His closing reminder: the RNN block is not only hidden states, bidirectional and stacked RNNs, LSTMs and GRUs. It also holds tokenization, embeddings and sequence-to-sequence models, which lead into Transformers.

## What he said while reviewing

*Paraphrased from the recording. Each heading links to the page with the full treatment.*

### PyTorch classes

- **[[4-pytorch-training/nn-module|nn.Module]]** is the base class of every model in the course, from logistic regression to Transformers. You inherit from it, call the parent constructor, and must write two methods: `__init__` and `forward`.
- Why that packaging helps: `forward` builds the computational graph, `.backward()` from the loss sends gradients back through it, and because all parameters live in one module the optimizer can be handed `model.parameters()`.
- A small module can be a block inside a larger one. His example: convolution, non-linearity, batch norm, repeated, written once and reused to build a deeper CNN.
- **[[4-pytorch-training/optimizers|Optimizers]]:** for this course "there's really no reason for us to look at anything other than SGD". SGD is gradient descent on mini-batches.
- For mini-batches: the gradient over millions of images cannot be computed at once, and the noise helps. A batch of 16 drawn from 10 classes cannot be evenly balanced, so each step is a little biased, which can keep the model from settling too early into a poor local minimum.
- Against: more steps are needed, and the noisy early gradients can make the start of training unproductive. That is the loss curve that creeps down and then "falls off a cliff".
- **Momentum** is an exponential moving average of past gradients:
$$
G^{(k)} = g^{(k)} + \mu\,G^{(k-1)},\qquad \theta^{(k+1)} = \theta^{(k)} - \alpha\,G^{(k)}.
$$
- A gradient from $m$ steps back carries the weight $\mu^{m}$. With $\mu = \tfrac12$ that is $\tfrac1{64}$ after six steps, which is why $\mu$ is usually $0.9$ or $0.99$.
- **Weight decay** is the L2 regularization from linear regression: a cheap way to discourage large, over-fitted weights.
- **[[4-pytorch-training/training-loop|The training loop]]**, in order: zero the gradients, forward pass, loss, `.backward()` from the loss, `optimizer.step()`. The optimizer was given the model's parameters, so one call updates all of them. Validation and logging follow.
- **[[4-pytorch-training/datasets-and-dataloaders|Dataset]]** has three required methods. `__init__` says how the data is found and loaded. `__len__` is what `len()` returns; you decide what length means, usually the number of input–output pairs. `__getitem__` is indexing, usually returning one pair $(x, y)$.
- **DataLoader** does the batching for SGD: batch size, shuffling, and optionally a sampler. One pass through the dataset is an epoch. In class the sampler made the training/validation split: one list of indices for each.

### Transformers

- **[[7-transformers/attention|Self-attention]], step by step.** The embedded tokens $Z$ ($N$ tokens, each of length $d_{emb}$) go through three separate linear layers to give queries, keys and values. The values keep the embedding length; queries and keys have their own dimension $H$. In a stack, the output of one layer is the next layer's $Z$.
- $S = QK^\top$ is a table of dot products, one per query–key pair, and a dot product measures alignment. Row $i$ answers: how much should token $i$ care about each token, itself included?
- **Why $Q$ and $K$ need separate projections:** if they were the same, $S$ would be symmetric and would lose information.
- **Why divide by $\sqrt H$:** longer vectors give larger dot products. Dividing keeps the spread of the scores about the same whatever $H$ is, and makes the gradients better behaved.
- **Why the softmax along each row:** it turns the scores into positive weights that sum to one. He described them as mixing proportions, not as probabilities; summing to one keeps the scale of the values from drifting.
- **The output** $O = AV$: each output row is a blend of all the value vectors, weighted by that token's row of $A$. If a token's weight on itself is 0.98, it comes out almost unchanged.
- **Scaled dot-product attention itself has no learnable parameters.** What is learned sits in the three projection layers.
- **Masked self-attention** (decoder): a token must not see later tokens, or the model would read off the answer it is being trained to predict. The mask adds 0 on and below the diagonal and $-\infty$ above it; $e^{-\infty} = 0$, so the softmax spreads all the weight over the present and earlier tokens.
- **Cross-attention** is the same computation with mixed sources: queries from the decoder (the output of its masked self-attention), keys and values from the encoder output.
- **Three gains over the sequence-to-sequence RNN** (see [[7-transformers/transformer-architecture|Transformer architecture]]):
  1. Computation runs in parallel, since nothing waits for a hidden state. On your own machine he expects roughly a two- to six-fold speed-up.
  2. Relationships between words are explicit attention weights, not something packed into one context vector.
  3. Encoder and decoder interact in every decoder layer through cross-attention, where the RNN passed one context vector whose influence fades as decoding goes on.
- **[[7-transformers/layer-norm-and-feed-forward|Feed-forward, add and norm]]:** the feed-forward block is a two-layer MLP after each attention block. The skip connection is the ResNet idea: output = input + what the block computed, so a layer with nothing to add can push its part toward zero. Layer norm normalizes within each example, a different choice from the batch norm used in CNNs.
- **[[7-transformers/positional-encoding|Positional encoding]]** is, in his ranking, the next most important piece after attention. Attention has no sense of order: shuffle the tokens in a fixed way and the model does exactly as well. The sinusoidal scheme is "a total mess to look at"; all the model needs is a distinct, well-behaved vector per position. A learned position embedding works just as well.
- **[[7-transformers/multi-head-attention|Multi-head attention]]:** split attention into several heads, each with its own query, key and value projections and with $H = d_{emb}/(\text{number of heads})$. Concatenating the heads gives back length $d_{emb}$, and one output matrix blends them. With this choice the **number of parameters does not depend on the number of heads** (Homework 6 showed it).
- The motivation for heads: each can attend to a different kind of relationship, for example nouns to nouns in one and adjectives to nouns in another. He added that in practice it is not that clean.
- **[[7-transformers/text-classification-with-transformers|Text classification]]:** there is a source sequence and a label but no target sequence, so only the encoder is needed: no masked self-attention, no cross-attention. A `<CLS>` token is put in front of the sequence and the prediction is read from its output. The same idea serves regression, for example predicting a star rating.
- **[[7-transformers/vision-transformer|Vision Transformer]]:** image patches cannot be looked up in a vocabulary, because a patch of side $P$ has $3P^2$ real-valued entries and no two patches match. So the image is tiled into patches (usually non-overlapping), each patch is flattened and passed through one linear layer, a learned position embedding is added, and a class token goes in front. From there the model is the same Transformer; a shallow MLP classifies from the class token.

### CNNs

- **Two problems with MLPs that CNNs answer** ([[5-deep-networks/convolution|Convolution]]). No spatial coherence: when the pixels of the clothing images were shuffled in one fixed order, the MLP trained just as well, though no person could tell what the images showed. And the first layer's size grows with the input: a $256\times256$ image is $2^{16}$ inputs per channel.
- **[[5-deep-networks/convolutional-layers|A convolutional layer]]:** each filter has as many channels as its input, with separate weights per channel. It slides over the input, multiplies and sums. Each filter produces one output channel, so 3 input channels and 2 filters give 2 output channels.
- Stride is how far the filter moves each step; padding is the border of implied zeros; kernel size is the side of the filter. For an odd kernel size $K$, padding $(K-1)/2$ keeps the output the same size as the input, which avoids off-by-one errors through the model.
- **Making feature maps smaller:** a stride above 1, or [[5-deep-networks/pooling|pooling]]. Pooling cuts the map into tiles and turns each into one number. Max pooling keeps the largest activation, the most confident feature.
- **The classification head:** global pooling reduces each channel's $H\times W$ values to one number, giving a vector of length $C$ whatever the image size. One fully connected layer then maps $C$ features to $M$ classes: a logistic regression on top of the CNN.
- **[[5-deep-networks/semantic-segmentation|Semantic segmentation]]** classifies every pixel. The usual shape is an encoder and a decoder (he called it an autoencoder model). The encoder shrinks the image and builds features. The decoder processes them and brings them back to the input size, by upsampling (a fixed rule, like dragging the corner of a picture) or by transposed convolution (learned).
- The last layer is a **$1\times1$ convolution**, which he described as logistic regression applied at each pixel.
- These are **[[5-deep-networks/fully-convolutional-networks|fully convolutional networks]]**: every learned operation is a convolution. A convolution's parameter count does not depend on the image size.
- **[[5-deep-networks/data-augmentation|Augmentation]]** enlarges the dataset for free, with diminishing returns (a flipped, zoomed picture of the same cat is still the same cat). It must not damage the meaning: changing colours is harmful if the bird species differ mainly by colour.
- **[[5-deep-networks/dropout|Dropout]]** randomly zeroes features so that the model cannot lean on one node for one kind of input. His story: a network for recognizing celebrities was found to have one neuron that fired only for Halle Berry. A robust model should still recognize her with that neuron muted.
- **[[5-deep-networks/batch-normalization|Batch norm]]** works per channel: take all $N\times H\times W$ values of that channel in the batch, subtract their mean and divide by their standard deviation. The learned $\gamma$ and $\beta$ then let the model choose a different spread and centre.
- **`.train()` and `.eval()`:** batch norm and dropout behave differently in the two modes. In evaluation no nodes are dropped and no statistics are gathered from the validation data.

## Two questions from the class

> [!question] What is the difference between the matrix $O$ and the matrix $S$?
> $S = QK^\top$ holds raw scores; after scaling and the row-wise softmax it becomes the weights $A$. $O$ is the result: with $N$ tokens there are $N$ value vectors, and each output row is a linear combination of them, with the weights read from that token's row of $A$. Each token gets its own row, so each token mixes the values in its own way. The point of the whole operation, as he put it, is that the data looks at itself to decide the mixing.

> [!question] Why not just pass an integer for the position?
> The positional encoding is added, element by element, to the token embedding. Adding (or attaching) integers would push the values into a very different range from the embeddings, which normalization keeps near zero mean and unit spread, and training would behave badly. A scheme that stays in a well-behaved range could work. Experience says the encoding does not have to be precise, only distinct for each position and well-behaved next to the embeddings.

Related: [[9-midterm-2/index]] · [[9-midterm-2/formula-sheet]] · [[9-midterm-2/fall-2025]] · [[9-midterm-2/skipped-topics]] · [[lectures]]
