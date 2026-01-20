"""
Instance segmentation metrics.
"""

import torch


class IoUMetric:
    def __init__(self, num_class):
        self.num_class = num_class
        self.total_correct = 0
        self.total_label = 0
        self.total_inter = 0
        self.total_union = 0

    def batch_pix_accuracy(self, predict, target, labeled):
        pixel_labeled = labeled.sum()
        pixel_correct = ((predict == target) & labeled).sum()
        assert pixel_correct <= pixel_labeled, "Correct area should be smaller than Labeled"
        return pixel_correct, pixel_labeled

    def batch_intersection_union(self, predict, target, num_class, labeled):
        predict = predict * labeled
        intersection = predict * (predict == target)

        area_inter = torch.histc(intersection.float(), bins=num_class, max=num_class, min=1)
        area_pred = torch.histc(predict.float(), bins=num_class, max=num_class, min=1)
        area_lab = torch.histc(target.float(), bins=num_class, max=num_class, min=1)
        area_union = area_pred + area_lab - area_inter
        assert (area_inter <= area_union).all(), "Intersection area should be smaller than Union area"
        return area_inter, area_union

    def process(self, predict, target):
        labeled = (target > 0) * (target <= self.num_class)
        correct, num_labeled = self.batch_pix_accuracy(predict, target, labeled)
        inter, union = self.batch_intersection_union(predict, target, self.num_class, labeled)
        self.total_correct += correct
        self.total_label += num_labeled
        self.total_inter += inter
        self.total_union += union

    def get_seg_metrics(self):
        pixAcc = 1.0 * self.total_correct / torch.max(torch.tensor(1), self.total_label)
        IoU = 1.0 * self.total_inter / torch.max(torch.tensor(1), self.total_union)
        mIoU = IoU.mean()
        return {"Pixel_Accuracy": pixAcc, "Mean_IoU": mIoU, "Class_IoU": dict(zip(range(self.num_class), IoU))}
