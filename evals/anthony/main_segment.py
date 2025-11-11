from multiprocessing import Process, Queue

import torch.multiprocessing as multiprocessing

from evals.instance_segmentation_finetune.ade20k import get_ADE

from .segmenting import train_model


def main(model_name, lrs):
    max_size = 10
    multiprocessing.set_sharing_strategy("file_system")
    bsz = 16
    train_loader = get_ADE(is_train=True, img_size=512, batch_size=bsz)
    val_loader = get_ADE(is_train=False, img_size=512, batch_size=bsz)
    end_epoch = 100

    queues = []
    processes = []
    config = {}
    config["total_steps"] = int(len(train_loader) * end_epoch)
    config["model_name"] = model_name
    # start processes
    for n in range(2):
        q = Queue(maxsize=max_size)
        p = Process(target=train_model, args=(q, n, config, end_epoch, lrs[n]))
        p.start()
        queues.append(q)
        processes.append(p)

    for epoch in range(end_epoch):
        print(f"From main thread, starting epoch: {epoch}")
        for batch in train_loader:
            for q in queues:
                q.put((batch, "train", epoch))

        for q in queues:
            q.put((None, "train", epoch))

        print("Starting validation")
        for batch in val_loader:
            for q in queues:
                q.put((batch, "val", epoch))

        for q in queues:
            q.put((None, "val", epoch))

    # finish data_loader
    for q in queues:
        q.put((None, None, epoch))

    # wait until training is done
    for p in processes:
        p.join()
    print("All training done")


if __name__ == "__main__":
    main(model_name="crossmae", lrs=[1e-5, 2e-5])
