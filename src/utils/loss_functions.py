import torch


class MSELossNoForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input: torch.Tensor, target: torch.Tensor, reduction: str = "mean"):
        # Compute the difference between input and target and save it.
        # This computation is only needed for the backward pass, but doing it
        # prematurely halves the memory requirement we need in the context.
        ctx.save_for_backward(input - target)
        ctx.reduction = reduction
        # Return a dummy scalar tensor (no forward computation)
        dummy = input.new_zeros((), requires_grad=True)
        return dummy

    @staticmethod
    def backward(ctx, grad_output):
        difference = ctx.saved_tensors[0]
        reduction = ctx.reduction

        scaling = 2.0
        if reduction == "mean":
            scaling *= difference.numel()
        # Chain rule: multiply by upstream gradient (usually 1)
        scaling = scaling * grad_output

        grad_input = scaling * difference
        grad_target = None  # No gradient w.r.t. target
        grad_reduction = None
        return grad_input, grad_target, grad_reduction
