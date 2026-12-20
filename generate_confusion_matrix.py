import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

csv_1dcnn = """accuracy,precision_incorrect,recall_incorrect,f1_incorrect,macro_f1,balanced_accuracy,roc_auc,tn,fp,fn,tp,model,test_person,seed,n_train_windows,n_val_windows,n_test_windows,best_epoch
0.89,0.8598726114649682,0.8598726114649682,0.8598726114649682,0.8846688160205499,0.8846688160205499,0.9596865088726376,221,22,22,135,1dcnn,P01,42,1439,170,400,20
0.6860759493670886,0.5529411764705883,0.3533834586466165,0.43119266055045874,0.607204721883621,0.6041726453538426,0.4439820926361706,224,38,86,47,1dcnn,P02,42,1446,168,395,22
0.6609686609686609,0.5703125,0.9419354838709677,0.7104622871046229,0.6507637896004215,0.6903554970375246,0.8107636603028309,86,110,9,146,1dcnn,P03,42,1488,170,351,29
0.8850855745721271,0.8493975903614458,0.8650306748466258,0.8571428571428571,0.8805141688577272,0.8817023292932316,0.9359194972317821,221,25,22,141,1dcnn,P04,42,1432,168,409,16
0.6916299559471366,0.5864197530864198,0.9693877551020408,0.7307692307692307,0.6849722442505948,0.7250039550704003,0.9084895586141434,124,134,6,190,1dcnn,P05,42,1398,157,454,13"""

csv_lstm = """accuracy,precision_incorrect,recall_incorrect,f1_incorrect,macro_f1,balanced_accuracy,roc_auc,tn,fp,fn,tp,model,test_person,seed,n_train_windows,n_val_windows,n_test_windows,best_epoch
0.935,0.9517241379310345,0.8789808917197452,0.9139072847682119,0.9308492247134232,0.9250871536788027,0.9875232628240413,236,7,19,138,cnn_lstm,P01,42,1439,170,400,10
0.4,0.2111111111111111,0.2857142857142857,0.24281150159744408,0.37297807784274717,0.3718647764449291,0.30488434827526834,120,142,95,38,cnn_lstm,P02,42,1446,168,395,24
0.7321937321937322,0.6918238993710691,0.7096774193548387,0.7006369426751592,0.7291844507190228,0.7298387096774194,0.8220868992758394,147,49,45,110,cnn_lstm,P03,42,1488,170,351,21
0.8312958435207825,0.7175925925925926,0.950920245398773,0.8179419525065963,0.8303832769366695,0.8514763828619881,0.9333133822135767,185,61,8,155,cnn_lstm,P04,42,1432,168,409,26
0.8546255506607929,0.7663934426229508,0.9540816326530612,0.85,0.8544871794871794,0.8665757000474609,0.934859990507831,201,57,9,187,cnn_lstm,P05,42,1398,157,454,27"""


def cm_akumulasi_dari_df(df: pd.DataFrame) -> np.ndarray:
    tn = int(df["tn"].sum())
    fp = int(df["fp"].sum())
    fn = int(df["fn"].sum())
    tp = int(df["tp"].sum())
    return np.array([[tn, fp], [fn, tp]])


def plot_cm_lopo(cm: np.ndarray, title: str, out_file: str):
    total = cm.sum()
    acc = (cm[0, 0] + cm[1, 1]) / total * 100
    labels = ["CORRECT", "INCORRECT"]

    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=300)
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    # Garis pemisah antar sel
    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    thresh = cm.max() * 0.55
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = val / total * 100
            text_color = "white" if val > thresh else "#111111"
            ax.text(
                j,
                i,
                f"{val}\n({pct:.2f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=12,
                fontweight="bold",
            )

    ax.set_title(
        f"{title}\n(Total LOPO  = {total} window | Accuracy = {acc:.2f}%)",
        fontsize=9,
        fontweight="bold",
        pad=9,
    )
    ax.set_xlabel("Predicted Class", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Actual Class", fontsize=10.5, fontweight="bold", labelpad=8)

    plt.tight_layout()
    plt.savefig(out_file, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    df_1d = pd.read_csv(io.StringIO(csv_1dcnn))
    df_lstm = pd.read_csv(io.StringIO(csv_lstm))

    cm_1d = cm_akumulasi_dari_df(df_1d)
    cm_lstm = cm_akumulasi_dari_df(df_lstm)

    print("1D-CNN Total CM ([[TN, FP], [FN, TP]]):\n", cm_1d)
    print("CNN-LSTM Total CM ([[TN, FP], [FN, TP]]):\n", cm_lstm)

    plot_cm_lopo(cm_1d, "Confusion Matrix Total 1D-CNN", "cm_total_1dcnn.png")
    plot_cm_lopo(cm_lstm, "Confusion Matrix Total CNN-LSTM", "cm_total_cnn_lstm.png")
    print("Selesai! File tersimpan: cm_total_1dcnn.png dan cm_total_cnn_lstm.png")