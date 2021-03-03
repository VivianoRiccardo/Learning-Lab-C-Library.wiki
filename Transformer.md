# Tips:

Your transformer is composed by n transformer encoder and m transformer decoder, n can be different from m. 

- Each decoder must be connected to, at least, 1 encoder
- Each decoder can be connected to more than 1 encoder
- Connections are showed by the matrix encoder_decoder_connections (dimension: n x m), if encoder_decoder_connections[i][j] != 0 then the decoder j is connected to the encoder i.
- The initialization of the transformer_encoder structure requires an "input_dimension" parameter. That parameter doesn't indicate the dimension of the input of the encoder, but of the attention layer inside the encoder.
- The initialization of the transformer_decoder structure requires an "input_dimension" parameter. That parameter doesn't indicate the dimension of the input of the decoder, but of the first attention layer inside the decoder.
- The initialization of the transformer_decoder structure requires a "left_dimension" parameter. That parameter indicates the dimension of the input for the second attention layer of the decoder, look at the figure at the bottom to get a clearer understanding

<p align="center">
  <img src="https://i.ibb.co/q0n99Yh/a.png" alt="logo">
</p>

- The initialization of the transformer_decoder structure requires a "encoder_input_dimension" parameter. That parameter indicates the dimension of the second attention mechanism

# How The fully connected dimensions must match with the dimension of the transformer:

You must have a number of fully connected layers for the encoder equals to 3* number of head of the multi-headed attention mechanism.
the input of each fcl layer must match only the input given during the feed forward and back propagation.
The output for each fcl layer, must match the input_dimension/n_head given in the initialization.

For the decoder you must have a number of fully connected layers equals to 3*(n_head1+n_head2)
the first 3*n_head1 fully connected layers are used for the first attention layer, the others for the second one.
the input of the first 3*n_head1 fcl must match only the dimension of the input given during the feed forward and back propagation.
The output instead must match the input_dimension/n_head1.

For the fc layers of the second attention layer instead we have a separation.
The fcls that match this computation: i%3 != 2, which i is the index of the fc layer, must have the input dimension that match the left_dimension, the others the input dimension must match the input_dimension of the decoder. The ouput must match the value encoder_input_dimension/n_head2.

# What's different:

You can have a linear feed forward + activation + other linear in the feed forward passage like in the classic way, but i decided to insert a model structure in that passage, in this way you can use everything a model can offer. For example if you want a convolutional layer + pooling + padding + other residual connections + group normalization + fully connect with dropout and so on... your transformer can have such a structure. Another difference: for the normalization passage, i used the scaled l2 normalization. It's showed that has the same effect of layer normalization and is also faster. Furthemore the linear computation for the attention mechanism is created using fully connected layers so you can add everything a fully connected layer can offer, (even though it should be just a linear passage)

# For who is not familiar with transformer
How to train these architectures? You should run once the encoder, then you should run the decoder feeding for each feed forward the time series data prediction that have been generated. Examples:
You have: "hello my name is riccardo" traduction in italian: "ciao il mio nome è riccardo" then you compute the feed forward for the encoders
with "hello my name is riccardo" as input, and then run the decoder with input, first begin flag, then with begin flag and ciao, then with begin flag ciao il, then with begin flag ciao il mio and so on... You sum up all the partial derivatives obtained with the back propagation for the decoder. And then you run the back propagation on the encoder. After that you can update the model. (I will consider to add the clipping function for transformer). 
Which tip can be used for feeding such inputs? The array passed as input to the decoder should be set to 0s except for those input that you are considering (the flag at the first feed forward, the flag and the "ciao" at the second one, and so on)
For further informations pls visit this link https://huggingface.co/blog/encoder-decoder