# Here some tricks to know how to use a recurrent model:

- each lstm cell computes the following calculations:


<p align="center">
  <img src="https://wikimedia.org/api/rest_v1/media/math/render/svg/2db2cba6a0d878e13932fa27ce6f3fb71ad99cf1" alt="logo">
</p>

- The size of h_t is the same of x_t to semplify the code, so if you have different sizes, just pad. For this reason each W and each U have the dimensions size*size

- after a back propagation passage you can receive as output the tensor dfioc, the partial derivatives of the first lstm cells in orizontal of the rmodel of f,i,o,c of the picture above.

- if you are using the rmodel in the test mode and you used right dropout during the training mode, remember that the h_t and c_t passed to the function of the feed forward have been deleted according to the dropout function, for this reason you have to shift the h_t and c_t arrays according to the dropout used for the lstm