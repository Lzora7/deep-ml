import torch

def cross_entropy(
    logits, # [Batch, Classes]
    targets # [Batch, ]
    ):
    # TODO: numerically stable mean cross-entropy

    max_by_class = torch.max(logits, dim=-1, keepdim=True).values

    logits_substr_max = logits - max_by_class
    log_exp = torch.log(torch.sum(torch.exp(logits_substr_max), dim=-1, keepdim=True))

    # вер-ность каждого класса
    log_probs = logits_substr_max - log_exp

    # отобрать корректные классы
    BATCH_SIZE = logits.shape[0]
    arr_batch = torch.arange(BATCH_SIZE)
    log_probs_correct = log_probs[arr_batch, targets]

    # усреднить 
    loss = -torch.mean(log_probs_correct, dim=-1)

    return loss


