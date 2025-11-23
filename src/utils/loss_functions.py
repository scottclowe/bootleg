import torch


class MSELossNoForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input: torch.Tensor, target: torch.Tensor, reduction: str = "mean"):
        # Compute the difference between input and target and save it.
        # This computation is only needed for the backward pass, but doing it
        # now halves the memory requirement we need in the context.
        ctx.save_for_backward(input - target)
        ctx.reduction = reduction
        # Return a dummy scalar tensor (no forward computation).
        # Match the device and dtype of input.
        dummy = input.new_zeros((), requires_grad=True)
        return dummy

    @staticmethod
    def backward(ctx, grad_output):
        # Recover the difference between input and target which we saved in the forward pass
        difference = ctx.saved_tensors[0]
        reduction = ctx.reduction
        # Constant scaling of 2.0 comes from derivative of mean squared error.
        scaling = 2.0
        # If we are simulating taking the mean (instead of summing or not reducing the loss)
        # we need to scale against the number of elements being averaged.
        if reduction == "mean":
            scaling /= difference.numel()
        # Usually grad_output is 1.0/world_size, but may differ if using a GradScaler.
        # Multiply grad_output by the constant term.
        grad_output *= scaling
        # Chain rule: multiply upstream gradient by the difference between input and target.
        grad_input = grad_output * difference
        grad_target = None  # No gradient w.r.t. target
        grad_reduction = None
        return grad_input, grad_target, grad_reduction
