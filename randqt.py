from PIL import Image
import io
import numpy as np
import albumentations as A
import random

class RandQt(A.ImageOnlyTransform):
    def __init__(
        self,
        subsampling="4:2:0",
        high=255,
        low=1,
        p=1.0,
    ):
        super().__init__(p=p)

        self.subsampling = subsampling
        self.high=high
        self.low=low

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        # Random JPEG quality factor


        image = Image.fromarray(img).convert("RGB")
        buffer = io.BytesIO()

        table1=[random.randint(self.low,self.high) for i in range(64)]
        table2=[random.randint(self.low,self.high) for i in range(64)]

        # Encode using noisy quantization tables
        image.save(
            buffer,
            format="JPEG",
            qtables=[table1,table2],
            subsampling=self.subsampling,
            optimize=True,
        )

        """ image.save(
            "transformed.jpg",
            format="JPEG",
            qtables=[table1,table2],
            subsampling=self.subsampling,
            optimize=True,
        ) """

        buffer.seek(0)

        converted_image = Image.open(buffer)
        converted_image.load()

        result = np.array(converted_image)

        converted_image.close()
        buffer.close()

        return result

    def get_transform_init_args_names(self):
        return (
            "subsampling",
            "qf_range",
            "noise_ratio",
        )

if __name__=="__main__":
    transform=RandQt(high=30,low=1)

    image=Image.open("test.jpeg").convert("RGB")
    image=np.array(image)

    imageTransformed=transform(image=image)["image"]
    Image.fromarray(imageTransformed).save("resultRandQtAttack.png")

    diff=np.abs(image.astype(int)-imageTransformed.astype(int))
    print("Mean Absolute Pixel Diff:",np.mean(diff))

    Image.fromarray((diff*10).clip(0,255).astype(np.uint8)).save("diffRandQtAttack.png")