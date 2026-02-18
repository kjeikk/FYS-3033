import numpy as np
from skimage.data import camera
import matplotlib.pyplot as plt

## Create a 4D tensor x and a 4D tensor w
x = np.array(camera()).reshape(1, 1, 512, 512)
w = np.concatenate(
    (
        np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]).reshape(1, 1, 3, 3),
        np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]]).reshape(1, 1, 3, 3),
    )
)

## Show shapes of x and w
print(x.shape)          # (1, 1, 512, 512)   (N, C, H, W)
print(w.shape)          # (2, 1, 3, 3)       (C_out, C_in, F_H, F_W)

## Show the image
plt.imshow(x[0, 0, :, :], cmap="gray")
plt.show()

# what is N, Cin, H and W: 
# N = batch size ( amount of images ) -> here 1 
# C_in (number of inp channels) -> here 1 (greyscale)

# F_H = filter_height
# F_W = filter_width
# C_in = nr channels in (1)
# C_out = nr channels out (two)

# if assume stride of 1: how mush im x be zero padded so that filtered 
# image contain same size? 

# H_out = H_in + 2p - F_H + 1 =  512 + 0 - 3 + 1 = 510     where p = zero-padding
# so p = 1, zero padding needs to be 1  to avoid loosing data around edges.


# 1b: create convolution operation and concolce wilter w with image x
# p = 1
def convolve_for_loops(image, filter,  p):
    nr, c_in, im_h, im_w = image.shape
    cf_out, cf_in, filt_h, filt_w = filter.shape
    
    im_padded = np.pad(image, ((0,0), (0,0), (p, p), (p, p)), mode = "constant")
    y  = np.zeros((nr, cf_out, im_h, im_w))
    for n in range(nr): 
        # looping over output channels (to enable more images futuristically)
        for c in range(cf_out):
            # loop over spatial positions
            for i in range(im_h):
                for j in range(im_w):
                    # sum over input channels and filter dims 
                    region = im_padded[n, :, i:i + filt_h, j:j + filt_w]
                    y[n, c, i, j] = np.sum(region * w[c])
                    
    return y

while False:
    y = convolve_for_loops(x, w, p = 1)
    print(y.shape)
    plt.subplot(1,3,1)
    plt.imshow(x[0,0], cmap='gray')
    plt.title("Original")

    plt.subplot(1,3,2)
    plt.imshow(y[0,0], cmap='gray')
    plt.title("filter 1")

    plt.subplot(1,3,3)
    plt.imshow(y[0,1], cmap='gray')
    plt.title("filter 2")
    plt.show()



# convert image into a matrix where each row is one receptive field (patch)
def im2col(x, hh, ww, stride):

    """
    Args:
      x: image matrix to be translated into columns, (C,H,W)
      hh: filter height
      ww: filter width
      stride: stride
    Returns:
      col: (new_h*new_w,hh*ww*C) matrix, each column is a cube that will convolve with a filter
            new_h = (H - hh) // stride + 1, new_w = (W-ww) // stride + 1
    """

    c, h, w = x.shape
    new_h = (h - hh) // stride + 1
    new_w = (w - ww) // stride + 1
    col = np.zeros([new_h*new_w,c*hh*ww])

    for i in range(new_h):
       for j in range(new_w):
           patch = x[..., i * stride: i * stride + hh , j * stride:j * stride + ww]
           col[i * new_w + j,:] = np.reshape(patch, -1)
           
    return col


# undo flattening after matrix multiplication 
def col2im(mul, h_prime, w_prime, C):
    """
      Args:
      mul: (h_prime*w_prime*w,F) matrix, each col should be reshaped to C*h_prime*w_prime when C>0, or h_prime*w_prime when C = 0
      h_prime: reshaped filter height
      w_prime: reshaped filter width
      C: reshaped filter channel, if 0, reshape the filter to 2D, Otherwise reshape it to 3D
    Returns:
      if C == 0: (F,h_prime,w_prime) matrix
      Otherwise: (F,C,h_prime,w_prime) matrix
    """
    F = mul.shape[1]
    if(C == 1):
        out = np.zeros([F, h_prime, w_prime])
        for i in range(F):
            col = mul[:, i]
            out[i, :, :] = np.reshape(col, (h_prime, w_prime))
    else:
        out = np.zeros([F, C, h_prime, w_prime])
        for i in range(F):
            col = mul[:, i]
            out[i, :, :] = np.reshape(col,(C, h_prime, w_prime))

    return out

# reverse in2col during backprop
def col2im_back(dim_col, h_prime, w_prime, stride, hh, ww, c):
    """
    Args:
      dim_col: gradients for im_col,(h_prime*w_prime,hh*ww*c)
      h_prime,w_prime: height and width for the feature map
      strid: stride
      hh,ww,c: size of the filters
    Returns:
      dx: Gradients for x, (C,H,W)
    """
    H = (h_prime - 1) * stride + hh
    W = (w_prime - 1) * stride + ww
    dx = np.zeros([c,H,W])
    for i in range(h_prime * w_prime):
        row = dim_col[i, :]
        h_start = (i / w_prime) * stride
        w_start = (i % w_prime) * stride
        dx[:, h_start : h_start + hh,w_start : w_start + ww] += np.reshape(row, (c, hh, ww))
    return dx

# implements concolution as matrix multi
def conv_forward_naive(x, w, b, conv_param):
  """
  A naive implementation of the forward pass for a convolutional layer.

  The input consists of N data points, each with C channels, height H and width
  W. We convolve each input with F different filters, where each filter spans
  all C channels and has height HH and width HH.

  Input:
  - x: Input data of shape (N, C, H, W)
  - w: Filter weights of shape (F, C, HH, WW)
  - b: Biases, of shape (F,)
  - conv_param: A dictionary with the following keys:
    - 'stride': The number of pixels between adjacent receptive fields in the
      horizontal and vertical directions.
    - 'pad': The number of pixels that will be used to zero-pad the input.

  Returns a tuple of:
  - out: Output data, of shape (N, F, H', W') where H' and W' are given by
    H' = 1 + (H + 2 * pad - HH) / stride
    W' = 1 + (W + 2 * pad - WW) / stride
  - cache: (x, w, b, conv_param)
  """
  out = None
  pad_num = conv_param['pad']
  stride = conv_param['stride']
  N,C,H,W = x.shape
  F,C,HH,WW = w.shape
  H_prime = (H+2*pad_num-HH) // stride + 1
  W_prime = (W+2*pad_num-WW) // stride + 1
  out = np.zeros([N,F,H_prime,W_prime])
  #im2col
  for im_num in range(N):
      im = x[im_num,:,:,:]
      im_pad = np.pad(im,((0,0),(pad_num,pad_num),(pad_num,pad_num)),'constant')
      im_col = im2col(im_pad,HH,WW,stride)
      filter_col = np.reshape(w,(F,-1))
      mul = im_col.dot(filter_col.T) + b
      out[im_num,:,:,:] = col2im(mul,H_prime,W_prime,1)
  cache = (x, w, b, conv_param)
  return out, cache


# implement backprops as matrix multiply
def conv_backward_naive(dout, cache):
  """
  A naive implementation of the backward pass for a convolutional layer.

  Inputs:
  - dout: Upstream derivatives.
  - cache: A tuple of (x, w, b, conv_param) as in conv_forward_naive

  Returns a tuple of:
  - dx: Gradient with respect to x
  - dw: Gradient with respect to w
  - db: Gradient with respect to b
  """
  dx, dw, db = None, None, None

  x, w, b, conv_param = cache
  pad_num = conv_param['pad']
  stride = conv_param['stride']
  N,C,H,W = x.shape
  F,C,HH,WW = w.shape
  H_prime = (H+2*pad_num-HH) // stride + 1
  W_prime = (W+2*pad_num-WW) // stride + 1

  dw = np.zeros(w.shape)
  dx = np.zeros(x.shape)
  db = np.zeros(b.shape)

  # We could calculate the bias by just summing over the right dimensions
  # Bias gradient (Sum on dout dimensions (batch, rows, cols)
  #db = np.sum(dout, axis=(0, 2, 3))

  for i in range(N):
      im = x[i,:,:,:]
      im_pad = np.pad(im,((0,0),(pad_num,pad_num),(pad_num,pad_num)),'constant')
      im_col = im2col(im_pad,HH,WW,stride)
      filter_col = np.reshape(w,(F,-1)).T

      dout_i = dout[i,:,:,:]
      dbias_sum = np.reshape(dout_i,(F,-1))
      dbias_sum = dbias_sum.T

      #bias_sum = mul + b
      db += np.sum(dbias_sum,axis=0)
      dmul = dbias_sum

      #mul = im_col * filter_col
      dfilter_col = (im_col.T).dot(dmul)
      dim_col = dmul.dot(filter_col.T)

      dx_padded = col2im_back(dim_col,H_prime,W_prime,stride,HH,WW,C)
      dx[i,:,:,:] = dx_padded[:,pad_num:H+pad_num,pad_num:W+pad_num]
      dw += np.reshape(dfilter_col.T,(F,C,HH,WW))
  return dx, dw, db