from augmentation.pipeline import Corruption

GENERATORS = ['BigGAN','SD_v1.4','SD_v1.5','ADM','GLIDE','Wukong','VQDM','Midjourney']
CONDITIONS = ['clean','jpeg_q65','resolution112','blur_sigma3']
CORRUPTIONS = {'clean':Corruption(), 'jpeg_q65':Corruption('jpeg'),
               'resolution112':Corruption('resolution'), 'blur_sigma3':Corruption('blur')}
MEAN = [0.48145466,0.4578275,0.40821073]
STD = [0.26862954,0.26130258,0.27577711]
