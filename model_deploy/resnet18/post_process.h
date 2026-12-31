#ifndef _RESNET18_POST_PROCESS_H_
#define _RESNET18_POST_PROCESS_H_

#include <ts_rne_c_api.h>

// resnet18 分类后处理：读输出 blob，反量化 + softmax + argmax，打印预测类别。
// 注意：模型 output-dequant=false，输出为 int8，需用 fCoeff 反量化。
void TS_Resnet18_PostProcess(RNE_BLOBS_S *outputBlobs);

#endif  // _RESNET18_POST_PROCESS_H_
