#include "post_process.h"
#include "imagenet_names.h"

#include <ts_rne_log.h>

// 仿照 model_convert/base/post_process.py：
//   读输出 blob -> 反量化(int8 -> float) -> argmax -> 打印 <predict_0  idx:XXX  class: 类名>
// 注意：模型 output-dequant=false，输出为 int8，需用 fCoeff 反量化。
void TS_Resnet18_PostProcess(RNE_BLOBS_S *outputBlobs)
{
    if (outputBlobs == NULL || outputBlobs->u32NBlob < 1) {
        TS_MPI_TRP_RNE_Error("resnet18 post: no output blob\n");
        return;
    }

    RNE_BLOB_S *blob = &outputBlobs->stpBlob[0];
    TS_S32 bitNum = blob->s32BitNum;
    TS_S32 uSize = bitNum / 8;                 // int8=1, int16=2, float32=4
    TS_U8 *base = (TS_U8 *)(blob->vpAddr);
    bool is_unsigned = blob->bIsUnsigned;
    float coeff = (blob->fCoeff != NULL) ? *(blob->fCoeff) : 1.0f;
    TS_S32 total = blob->s32N * blob->s32C * blob->s32H * blob->s32W;

    TS_MPI_TRP_RNE_Info("cls output: N=%d C=%d H=%d W=%d bitNum=%d coeff=%f\n",
                        blob->s32N, blob->s32C, blob->s32H, blob->s32W, bitNum, coeff);

    if (total <= 0) {
        TS_MPI_TRP_RNE_Error("resnet18 post: invalid output size\n");
        return;
    }

    // 反量化 + argmax（对齐 Python 的 np.argmax，不做 softmax）
    int top1 = 0;
    float maxv = -1e30f;
    for (TS_S32 i = 0; i < total; ++i) {
        float v;
        TS_U8 *p = base + (size_t)i * uSize;
        if (bitNum == 32) {
            v = *(float *)p;
        } else {
            TS_S32 d = 0;
            if (uSize == 1) {
                d = is_unsigned ? (TS_S32)(*(TS_U8 *)p) : (TS_S32)(*(TS_S8 *)p);
            } else if (uSize == 2) {
                d = is_unsigned ? (TS_S32)(*(TS_U16 *)p) : (TS_S32)(*(TS_S16 *)p);
            } else {
                d = *(TS_S32 *)p;
            }
            v = (float)d * coeff;
        }
        if (v > maxv) {
            maxv = v;
            top1 = i;
        }
    }

    TS_MPI_TRP_RNE_Info("<predict_0  idx:%d\tclass: %s>\n", top1, kImageNetNames[top1]);
}
