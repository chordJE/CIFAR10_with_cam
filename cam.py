import os, random
import numpy as np 

import torch 
import torch.nn as nn
import torch.optim as optim 
import torch.nn.functional as F 

from torch.utils.data import DataLoader, SubsetRandomSampler 

import torchvision
import torchvision.transforms as transforms

import matplotlib.pyplot as plt 
import wandb

#커스터마이징한 함수
import custom 
import main 

#cam을 생성하는 함수 
#model = 훈련이 끝난 모델
#input_tensor = 데이터셋에서 들어오는 1개의 이미지 데이터
#name = 이름
#class_idx = 클래스 인덱스
def generate_cam(model, input_tensor, name, class_idx=None):
    #모델을 평가 구조로 전환 -> 가중치 업데이트를 하지 않겠다.
    model.eval()

    #index가 None일 때는, input_tensor를 model에 돌려서 예측된 class를 사용함
    with torch.no_grad():
        #outputs = model(input_tensor) -> 순전파(model.train()) or 추론(model.eval())
        #logits 확률 -> 라벨(클래스)에 대한 확률
        logits = model(input_tensor)
        if class_idx is None:
            #logits을 통해 퍼센트를 계산하고,
            #가장 높은 가능성을 가진 한 개(dim=1)의 인덱스 숫자(.item())을 가져옴
            class_idx = logits.argmax(dim=1).item() 

    #만약 class_idx가 None이 아닌 경우
    if isinstance(class_idx, torch.Tensor):
        class_idx = class_idx.item()

    #구현 사항 : model.last_conv_features를 가져옴(1, 128, 8, 8)
    conv_feature = model.last_conv_features
    conv_feature = conv_feature.squeeze(0) #(1, 128, 8, 8)의 0번 채널을 없애고 (128, 8, 8)로 축소함

    #model.classifier.weight[class_idx] 로 class weight의 성분을 가져옴
    class_weight = model.classifier.weight[class_idx]

    #conv_features의 128개의 feature에 해당하는 class_weight 성분을
    #각 8*8 heatmap 에 곱해서 다 더해줌(더하는 건 곱한 다음에 feature차원 방향으로) -> 8*8
    cam_base = torch.zeros(8, 8, dtype=conv_feature.dtype)

    #128개 채널의 길이만큼
    for c in range(conv_feature.shape[0]):
        cam_base += class_weight[c] * conv_feature[c]

    #nn.ReLU <-> F.relu
    cam_base = F.relu(cam_base)

    #cam값을 0~1사이로 min-max 정규화
    cam_base_min, cam_base_max = cam_base.min(), cam_base.max()
    cam_result = (cam_base - cam_base_min)

    #interpolate (8, 8) -> (32, 32)사이즈로 업스케일 하기 위해 interpolate(보간)
    cam_draw = F.interpolate(cam_result, size=(32, 32), mode='bilinear')

    #다시 2차원으로 축소
    #(1, 128, 8, 8) -> (32, 32)
    cam_draw = cam_draw.squeeze(0).squeeze(0)

    draw_graph(input_tensor, cam_draw, name)

def denormalize(image, mean, std):
    return image*std +mean

#input_tensor(데이터셋의 그림 데이터 1장), cam(가중치에서 주목한 곳), name(이름), alpha(투명도)
def draw_graph(input_tensor, cam, name, alpha=0.5):
    #인풋 텐서의 차원 적용 및 정규화
    #cpu로 옮기고 차원 재배치, 복원
    input_tensor = input_tensor[0]

    #tensor를 numpy형태로 변형 : tensor C, H, W 형태 -> numpy H, W, C 형태
    image = input_tensor.detach().cpu().permute(1, 2, 0).numpy().astype('float32')

    #정규화 복원(0~1) => 0~255의 범위로 되돌려줌(denoramlize)
    mean = (0.4914, 0.4822, 0.4465)
    mean = np.array(mean, dtype='float32')

    std = (0.2470, 0.2435, 0.2616)
    std = np.array(std, dtype='float32')

    image = denormalize(image, mean, std)

    #cam의 numpy 변환
    cam = cam.detach().cpu().numpy()

    #그려주는 코드
    plt.figure(figsize=(4, 4))
    plt.imshow(image)
    plt.imshow(cam, cmap='bwr', alpha=alpha)
    plt.axis('off')
    plt.savefig(f'./{name}.png', transparent=True)

if __name__ == '__main__':
    #가장 좋은 성과를 낸 pt 파일을 load
    model_weight_path = './checkpoints/cifar10_cnn_best.pth'

    #모델 객체 생성
    model = main.SimpleCIFAR10CNN(num_classes=10)

    checkpoint = torch.load(model_weight_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(model)

    #클래스별로 데이터 정리
    train_loader, _ = main.get_dataloader(batch_size=64)

    #--------- 각 데이터의 '클래스' 별로 10개씩 데이터(이미지)를 가져와서 cam을 그리고 저장 ------
    count = 0
    class_save = {i:0 for i in range(10)} # {0:0, 1:0, 2:0 ... ,9:0}

    for images, labels in train_loader:
        #클래스별로 카운트를 수집
        #하나의 배치 사이즈 안에서(images.size(0))
        for c in range(images.size(0)):
            per_label = labels[c].item() #한 개의 라벨 가져오기

            #이미 class_save[클래스] 의 개수가 10개 이상이면 아래의 코드를 실행하지 않음
            if class_save[per_label] >= 10:
                continue

            #image 한 개를 가져옴(3, 32, 32) -> unsqueeze함(1, 3, 32, 32)
            input_tensor = images[c].unsqueeze(0) 

            #파일 이름 세팅
            # 0_1.png (0번 클래스의 0번째)
            filename = f'{per_label}_{class_save[per_label]}'
            generate_cam(model, input_tensor, filename, class_idx=per_label)

            #결과물이 수집되었으므로 개수를 +1 함
            class_save[per_label] += 1
        
        #class_save안의 모든 값 요소(number)를 하나의 list인 checks로 만듦
        checks = [number for number in class_save.values()]

        #checks안의 모든 요소가 10개 이상인지 확인, 10개 이상이면 break
        if all(x >= 10 for x in checks):
            break



            

