# Benchy: models that are not DeepLabCut

**Status:** closed, 2026-12-27. The user decided to delete the code
([ADR-071F](../decisions/entries/071F-dependencies-environments-and-folders.md)). It stays in the history of
`main`, in `dlc_training/`.

The project Benchy tracks a 3D-printed boat. Two of its experiments compared DeepLabCut (DLC) with another
kind of model. This note keeps their design and their limits. The measured results were never in this repository:
they are with the data of the project (`comparison.json` of each experiment). So this note gives no winner.

## Questions

1. Is YOLO26n Pose better than the ResNet-50 of DLC for one rigid object, and do rendered images help?
2. Can a network give the pose of the object directly, with no keypoints?

## YOLO and rendered images

As documented by the notes of the experiment:

- YOLO26n Pose was trained with the official trainer [@ultralyticsPose2026] on the images of the DLC run: 157
  training images, 12 development images and 50 points.
- The comparison is not equal. The DLC model had the training of all earlier rounds, and YOLO started from its
  standard weights. The confidence values of the two do not have the same meaning.
- The development labels come from an automatic fit of the geometry. They are not independent ground truth.
- YOLO needs a box. The box was the bounds of all points plus 10 %.
- The rendered images were a boat on photos of the room: 192 images from 4 cameras. They had no hand in front of the
  boat and no motion blur. Three of the 50 points had no label in the real or the rendered images.
- Open question: the trainer sets one tolerance for all points when the point set is not COCO
  [@ultralyticsPoseDataset2026]. Its effect on a small object was not tested.
- The ONNX export of YOLO [@ultralyticsExport2026] was not used. No speed of an exported file is known.

## Direct pose network

As documented by the notes of the experiment:

- A ResNet-18 [@torchvisionResnet18] gave the rotation, as two columns of the matrix [@zhou2019Rotation], and the
  position of the object from one 224-pixel crop.
- Its labels came from the geometry fit, so its error is the difference from that fit.
- It gives a pose for each image. A pose from the network is no proof that the pose is correct, and one outline can fit
  more than one pose.
- Its errors use all 50 points, and those of DLC use the visible points. The two numbers cannot be compared.

## Next step

None. Before a new comparison, label a set of real images by hand, and compare both models on it from the same
starting weights. Without such a set, the result shows only which model copies the automatic labels better.
