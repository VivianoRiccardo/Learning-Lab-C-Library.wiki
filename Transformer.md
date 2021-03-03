Tips:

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