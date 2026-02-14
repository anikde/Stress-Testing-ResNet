import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool  = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1   = nn.Linear(16 * 5 * 5, 120)
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1   = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.bn3   = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out
<<<<<<< HEAD
=======

>>>>>>> 43d344349096f43013d5a591f369da785db9560d
class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10, use_dropout=False):
        super(ResNet, self).__init__()
        self.in_planes   = 64
        self.use_dropout = use_dropout

        self.conv1  = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1    = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64,  num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # CONSTRAINED IMPROVEMENT: single dropout before classifier
        if use_dropout:
            self.dropout = nn.Dropout(p=0.3)

        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers  = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        if self.use_dropout:
            out = self.dropout(out)      # applied only in improved model
        out = self.linear(out)
        return out

def ResNet18(use_dropout=False):
    return ResNet(BasicBlock, [2, 2, 2, 2], use_dropout=use_dropout)

def ResNet34(use_dropout=False):
    return ResNet(BasicBlock, [3, 4, 6, 3], use_dropout=use_dropout)

def ResNet50(use_dropout=False):
    return ResNet(Bottleneck, [3, 4, 6, 3], use_dropout=use_dropout)

def ResNet101(use_dropout=False):
    return ResNet(Bottleneck, [3, 4, 23, 3], use_dropout=use_dropout)

def ResNet152(use_dropout=False):
    return ResNet(Bottleneck, [3, 8, 36, 3], use_dropout=use_dropout)

class CIFARModel:
    def __init__(self, model_type='resnet18', device='cuda', use_dropout=False):
 
        self.device = device

        if model_type == 'resnet18':
            self.net = ResNet18(use_dropout=use_dropout)
        elif model_type == 'resnet34':
            self.net = ResNet34(use_dropout=use_dropout)
        elif model_type == 'resnet50':
            self.net = ResNet50(use_dropout=use_dropout)
        elif model_type == 'resnet101':
            self.net = ResNet101(use_dropout=use_dropout)
        elif model_type == 'resnet152':
            self.net = ResNet152(use_dropout=use_dropout)
        elif model_type == 'lenet':
            self.net = Net()     
        else:
            self.net = ResNet18(use_dropout=use_dropout)  # default

        tag = "(+Dropout)" if use_dropout else "(Baseline)"
        print(f"Model: {model_type} {tag}")

        self.net = self.net.to(self.device)
        if self.device == 'cuda':
            self.net = torch.nn.DataParallel(self.net)
            cudnn.benchmark = True

    def get_model(self):
        return self.net
