import numpy as np
np.random.seed(123)
from PIL import Image
import matplotlib.pyplot as plt
import os

#============================================================(a)============================================================
def create_blur_kernel_type1(n, j=0, k=12):
    A = np.zeros((n, n))

    a = np.array([k - i for i in range(k)])
    weight = (2 / (k * (k + 1))) * a

    for i, aindex in enumerate(weight):
        a_idx = n + j - i
        if a_idx >= 1 and a_idx <= 2 * n - 1:
            if a_idx < n:
                length = a_idx
                row = 0
                col = n - a_idx
            else:
                length = 2 * n - a_idx
                row = a_idx - n
                col = 0

            for q in range(length):
                A[row + q, col + q] = aindex

    return A

def create_blur_kernel_type2(n, j=1, k=15):
    A = np.zeros((n, n))

    a = np.array([k - i for i in range(k)])
    weight = (2 / (k * (k + 1))) * a

    for i, aindex in enumerate(weight):
        a_idx = n + j - i
        if a_idx >= 1 and a_idx <= 2 * n - 1:
            if a_idx < n:
                length = a_idx
                row = 0
                col = n - a_idx
            else:
                length = 2 * n - a_idx
                row = a_idx - n
                col = 0

            for q in range(length):
                A[row + q, col + q] = aindex

    return A

def load_and_process_image(image_path):
    try:
        im = Image.open(image_path)
        if im.mode != 'L':
            im = im.convert('L')
        img = np.array(im)
        img = img.astype(np.float64) / 255.0
        return img
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None


def apply_blur(X, A_l, A_r):
    return A_l @ X @ A_r


def calculate_psnr(original, reconstructed):
    mse = np.mean((original - reconstructed) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 10 * np.log10(1.0 / mse)
    return psnr


def create_blurred_images():
    image_files = [
        '1024_mountain_original.png',
        '256_hand_original.png'
    ]

    os.makedirs('blurred_results', exist_ok=True)

    results = []

    for img_file in image_files:
        img_path = f'/Users/zhouyihan/desktop/test_images/{img_file}'

        X = load_and_process_image(img_path)
        if X is None:
            print(f"Could not load {img_path}. Please check the file exists.")
            continue

        n = X.shape[0]
        image_name = img_file.replace('_original.png', '')

        print(f"\nProcessing image: {image_name}, size: {n}x{n}")

        print("Creating Scenario 1 blur kernels...")
        A_l1 = create_blur_kernel_type1(n, j=0, k=12)
        A_r1 = create_blur_kernel_type2(n, j=1, k=15)

        print("Creating Scenario 2 blur kernels...")
        A_l2 = create_blur_kernel_type1(n, j=0, k=12)
        A_r2 = create_blur_kernel_type2(n, j=1, k=30)

        print("Applying blur operations...")
        B1 = apply_blur(X, A_l1, A_r1)
        B2 = apply_blur(X, A_l2, A_r2)

        results.append({
            'name': image_name,
            'size': n,
            'original': X,
            'blurred1': B1,
            'blurred2': B2,
            'kernels1': (A_l1, A_r1),
            'kernels2': (A_l2, A_r2),
        })

        plt.figure(figsize=(15, 5))

        plt.subplot(1, 3, 1)
        plt.imshow(X, cmap='gray')
        plt.title(f'Original: {image_name}\nSize: {n}x{n}')
        plt.axis('off')

        plt.subplot(1, 3, 2)
        plt.imshow(B1, cmap='gray')
        plt.title(f'Scenario 1')
        plt.axis('off')

        plt.subplot(1, 3, 3)
        plt.imshow(B2, cmap='gray')
        plt.title(f'Scenario 2')
        plt.axis('off')

        plt.tight_layout()
        plt.savefig(f'blurred_results/{image_name}_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()

        plt.imsave(f'blurred_results/{image_name}_original.png', X, cmap='gray')
        plt.imsave(f'blurred_results/{image_name}_blurred1.png', B1, cmap='gray')
        plt.imsave(f'blurred_results/{image_name}_blurred2.png', B2, cmap='gray')

        plt.figure(figsize=(12, 4))

        plt.subplot(2, 4, 1)
        plt.imshow(A_l1, cmap='hot')
        plt.title('A_l1 - Scenario 1')
        plt.colorbar()

        plt.subplot(2, 4, 2)
        plt.imshow(A_r1, cmap='hot')
        plt.title('A_r1 - Scenario 1')
        plt.colorbar()

        plt.subplot(2, 4, 3)
        plt.imshow(A_l2, cmap='hot')
        plt.title('A_l2 - Scenario 2')
        plt.colorbar()

        plt.subplot(2, 4, 4)
        plt.imshow(A_r2, cmap='hot')
        plt.title('A_r2 - Scenario 2')
        plt.colorbar()

        plt.tight_layout()
        plt.savefig(f'blurred_results/{image_name}_kernels.png', dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved results for {image_name}")

    return results


def analyze_kernels(results):
    print("\n" + "=" * 60)
    print("BLUR KERNEL ANALYSIS")
    print("=" * 60)

    for result in results:
        A_l1, A_r1 = result['kernels1']
        A_l2, A_r2 = result['kernels2']
        n = result['size']

        print(f"\nImage: {result['name']} (size: {n}x{n})")

        print(f"\nSample kernel values (first 5x5 block):")
        print("A_l1[0:5, 0:5]:")
        print(A_l1[:5, :5])
        print("A_l2[0:5, 0:5]:")
        print(A_l2[:5, :5])

        print(f"\nSample kernel values (first 5x5 block):")
        print("A_r1[0:5, 0:5]:")
        print(A_r1[:5, :5])
        print("A_r2[0:5, 0:5]:")
        print(A_r2[:5, :5])

def save_kernel_info(results):
    for result in results:
        A_l1, A_r1 = result['kernels1']
        A_l2, A_r2 = result['kernels2']

        filename = f"blurred_results/{result['name']}_kernel_info.txt"
        with open(filename, 'w') as f:
            f.write(f"Kernel Analysis for {result['name']}\n")
            f.write("=" * 50 + "\n\n")

            f.write("A_l1 matrix (first 10x10):\n")
            np.savetxt(f, A_l1[:10, :10], fmt='%.4f')
            f.write("\nA_r1 matrix (first 10x10):\n")
            np.savetxt(f, A_r1[:10, :10], fmt='%.4f')

            f.write("A_l2 matrix (first 10x10):\n")
            np.savetxt(f, A_l2[:10, :10], fmt='%.4f')
            f.write("\nA_r2 matrix (first 10x10):\n")
            np.savetxt(f, A_r2[:10, :10], fmt='%.4f')

if __name__ == "__main__":
    print("Starting Part (a): Image Blurring")
    print("=" * 50)
    print("Target images: 1024_mountain_original.png, 256_hand_original.png")

    results = create_blurred_images()

    if results:
        analyze_kernels(results)

        save_kernel_info(results)

        print("\n" + "=" * 50)
        print("PART (a) COMPLETED SUCCESSFULLY")
        print("=" * 50)
        print("Generated files in 'blurred_results/' directory:")
    else:
        print("No images were processed successfully.")
        print("Please ensure your image files are in 'test_images/originals/' directory:")
        print("- 1024_mountain_original.png")
        print("- 256_hand_original.png")

#============================================================(b)============================================================
from numpy.linalg import solve, norm
from scipy.linalg import lu_factor, lu, qr, solve_triangular
from PIL import Image
import matplotlib.pyplot as plt
import time
def reconstruct_LU(B, A_l, A_r):
    start = time.time()
    n = A_l.shape[0]

    P1, L1, U1 = lu(A_l)   # P1 @ A_l = L1 @ U1
    P2, L2, U2 = lu(A_r)   # P2 @ A_r = L2 @ U2

    RHS1 = P1 @ B

    S = solve_triangular(L1, RHS1, lower=True, unit_diagonal=True, check_finite=False)

    Y = solve_triangular(U1, S, lower=False, check_finite=False)

    D = Y.T

    W = solve_triangular(U2.T, D, lower=True, check_finite=False)

    V = solve_triangular(L2.T, W, lower=False, unit_diagonal=False, check_finite=False)

    Zt = P2.T @ V

    X_rec = Zt.T

    elapsed = time.time() - start
    return X_rec, elapsed


from scipy.linalg import qr, solve_triangular
def reconstruct_QR(B, A_l, A_r, tol_diag=1e-12):
    start = time.time()

    Ql, Rl = qr(A_l, mode='economic')
    Qr, Rr = qr(A_r, mode='economic')


    try:
        QlT_B = Ql.T @ B
        Y = solve_triangular(Rl, QlT_B, lower=False, check_finite=False)
    except Exception as e:
        print(f"[QR] Stage 1 failed: {e}")
        Rl_inv = np.linalg.pinv(Rl)
        Y = Rl_inv @ QlT_B

    YT = Y.T

    diag_Rr = np.diag(Rr)
    small_diag_mask = np.abs(diag_Rr) < tol_diag

    if np.any(small_diag_mask):
        print(f"[QR] Found {np.sum(small_diag_mask)} small diagonal elements, applying correction")
        Rr_corrected = Rr.copy()
        for i in np.where(small_diag_mask)[0]:
            sign = np.sign(Rr_corrected[i, i])
            if sign == 0:
                sign = 1
            Rr_corrected[i, i] = sign * tol_diag
        W = solve_triangular(Rr_corrected.T, YT, lower=True, check_finite=False)
    else:
        W = solve_triangular(Rr.T, YT, lower=True, check_finite=False)

    X_rec = (Qr @ W).T

    elapsed = time.time() - start
    diagnostics = {
        'cond_A_l': float(np.linalg.cond(A_l)),
        'cond_A_r': float(np.linalg.cond(A_r)),
        'min_diag_Rl': float(np.min(np.abs(np.diag(Rl)))) if Rl.size else None,
        'min_diag_Rr': float(np.min(np.abs(np.diag(Rr)))) if Rr.size else None,
    }
    return X_rec, elapsed, diagnostics
def analyze_reconstruction(results):
    print("\n" + "="*60)
    print("PART (b) — Reconstruction using LU and QR")
    print("="*60)

    for result in results:
        name = result["name"]
        print(f"\nProcessing reconstruction for image: {name}")

        for case in ["kernels1", "kernels2"]:
            A_l, A_r = result[case]
            B = result["blurred1"] if case == "kernels1" else result["blurred2"]
            X_true = result["original"]

            print(f"\n  === {case.upper()} ===")

            X_LU, t_LU = reconstruct_LU(B, A_l, A_r)
            err_LU = norm(X_LU - X_true, 'fro') / norm(X_true, 'fro')

            X_QR, t_QR, info_QR = reconstruct_QR(B, A_l, A_r)
            err_QR = norm(X_QR - X_true, 'fro') / norm(X_true, 'fro')

            print(f"  LU reconstruction:")
            print(f"     Time: {t_LU:.4f} sec")
            print(f"     Relative error: {err_LU:.3e}")

            print(f"  QR reconstruction:")
            print(f"     Time: {t_QR:.4f} sec")
            print(f"     Relative error: {err_QR:.3e}")

            plt.imsave(
                f"blurred_results/{name}_{case}_reconstructed_LU.png",
                np.clip(X_LU, 0, 1),
                cmap="gray"
            )
            plt.imsave(
                f"blurred_results/{name}_{case}_reconstructed_QR.png",
                np.clip(X_QR, 0, 1),
                cmap="gray"
            )

    print("\nReconstruction completed. Images saved in blurred_results/")
print("\nStarting Part (b): Reconstruction")
analyze_reconstruction(results)
print("\nPART (b) COMPLETED SUCCESSFULLY")


# ============================================================(c)============================================================
def householder_qr(A):
    A = A.copy().astype(float)
    m, n = A.shape
    vs = []

    for k in range(n):
        x = A[k:, k]

        norm_x = np.linalg.norm(x)
        if norm_x == 0:
            vs.append(np.zeros_like(x))
            continue

        alpha = -np.sign(x[0]) * norm_x
        v = x.copy()
        v[0] -= alpha
        v /= np.linalg.norm(v)

        A[k:, k:] -= 2 * np.outer(v, v @ A[k:, k:])

        vs.append(v)

    R = np.triu(A[:n, :])
    return R, vs
def apply_Q(vs, M):
    M = M.copy().astype(float)
    m = M.shape[0]
    for k, v in enumerate(vs):
        rows = slice(k, m)
        M_rows = M[rows, :]
        tmp = v @ M_rows
        M_rows -= 2.0 * np.outer(v, tmp)
        M[rows, :] = M_rows
    return M

def apply_QT(vs, M):
    M = M.copy().astype(float)
    m = M.shape[0]
    for k in reversed(range(len(vs))):
        v = vs[k]
        if v.size == 0:
            continue
        rows = slice(k, m)
        M_rows = M[rows, :]
        tmp = v @ M_rows
        M_rows -= 2.0 * np.outer(v, tmp)
        M[rows, :] = M_rows
    return M


def reconstruct_householder(B, A_l, A_r):
    import time
    import numpy as np
    from scipy.linalg import solve_triangular

    t0 = time.time()

    Rl, vs_l = householder_qr(A_l)
    Rr, vs_r = householder_qr(A_r)

    QlT_B = apply_QT(vs_l, B)

    try:
        Y = solve_triangular(Rl, QlT_B[:Rl.shape[0], :], lower=False, check_finite=False)
    except:
        Y = np.linalg.lstsq(Rl, QlT_B[:Rl.shape[0], :], rcond=None)[0]

    YT = Y.T
    try:
        W = solve_triangular(Rr.T, YT[:Rr.shape[0], :], lower=True, check_finite=False)
    except:
        W = np.linalg.lstsq(Rr.T, YT[:Rr.shape[0], :], rcond=None)[0]

    Qr_W = apply_Q(vs_r, W)
    X_rec = Qr_W.T

    elapsed = time.time() - t0

    diag = {
        "min_diag_Rl": float(np.min(np.abs(np.diag(Rl)))),
        "min_diag_Rr": float(np.min(np.abs(np.diag(Rr)))),
        "cond_A_l": float(np.linalg.cond(A_l)),
        "cond_A_r": float(np.linalg.cond(A_r)),
    }

    return X_rec, elapsed, diag


def analyze_householder(results):
    print("\n" + "="*60)
    print("PART (c) — Reconstruction using Householder QR")
    print("="*60)

    for result in results:
        name = result["name"]
        X_true = result["original"]

        print(f"\nProcessing reconstruction for image: {name}")

        for case in ["kernels1", "kernels2"]:
            print(f"\n  === {case.upper()} ===")

            A_l, A_r = result[case]
            B = result["blurred1"] if case == "kernels1" else result["blurred2"]

            res = reconstruct_householder(B, A_l, A_r)

            if len(res) == 3:
                X_HH, t_HH, info_HH = res
            else:
                X_HH, t_HH = res
                info_HH = {}

            # error
            err_HH = np.linalg.norm(X_HH - X_true, 'fro') / np.linalg.norm(X_true, 'fro')

            print(f"  Householder:")
            print(f"     Time: {t_HH:.4f} sec")
            print(f"     Relative error: {err_HH:.3e}")

            # save image
            plt.imsave(
                f"blurred_results/{name}_{case}_reconstructed_householder.png",
                np.clip(X_HH, 0, 1),
                cmap="gray"
            )

    print("\nHouseholder reconstruction completed.")

print("\nStarting Part (c): Reconstruction with Householder QR")
analyze_householder(results)
print("\nPART (c) COMPLETED SUCCESSFULLY")

# ============================================================(d)============================================================
def analyze_qr_comparison(results):
    print("\n" + "="*60)
    print("PART (d) — Compare QR vs Householder")
    print("="*60)

    for result in results:
        name = result["name"]
        X_true = result["original"]
        print(f"\nImage: {name}")

        for case in ["kernels1", "kernels2"]:
            A_l, A_r = result[case]
            B = result["blurred1"] if case == "kernels1" else result["blurred2"]
            print(f"\n  --- {case.upper()} ---")

            X_qr, t_qr, info_qr = reconstruct_QR(B, A_l, A_r)
            err_builtin = np.linalg.norm(X_qr - X_true, 'fro') / np.linalg.norm(X_true, 'fro')

            X_hh, t_hh, info_hh = reconstruct_householder(B, A_l, A_r)
            err_custom = np.linalg.norm(X_hh - X_true, 'fro') / np.linalg.norm(X_true, 'fro')

            print("QR:")
            print(f"   Time: {t_qr:.4f} s, Relative error: {err_builtin:.3e}")

            print(f"   cond(A_l)={info_qr.get('cond_A_l', np.linalg.cond(A_l)):.2e}, "
                  f"cond(A_r)={info_qr.get('cond_A_r', np.linalg.cond(A_r)):.2e}")

            print("Householder:")
            print(f"   Time: {t_hh:.4f} s, Relative error: {err_custom:.3e}")
            print(f"   cond(A_l)={info_hh['cond_A_l']:.2e}, cond(A_r)={info_hh['cond_A_r']:.2e}")

    print("\nComparison completed.")

analyze_qr_comparison(results)
# ============================================================(e)============================================================
def reconstruct_least_squares(B, A_l, A_r, rcond=None, verbose=False):
    t0 = time.time()

    A_l_pinv = np.linalg.pinv(A_l, rcond=rcond)
    A_r_pinv = np.linalg.pinv(A_r, rcond=rcond)

    X_rec = A_l_pinv @ B @ A_r_pinv

    cpu_time = time.time() - t0

    if verbose:
        try:
            cond_l = np.linalg.cond(A_l)
            cond_r = np.linalg.cond(A_r)
            print(f"[reconstruct_least_squares] time={cpu_time:.4f}s, cond(A_l)={cond_l:.2e}, cond(A_r)={cond_r:.2e}, rcond={rcond}")
        except Exception:
            print(f"[reconstruct_least_squares] time={cpu_time:.4f}s, rcond={rcond}")

    return X_rec
def analyze_least_squares(results):
    print("\n" + "="*60)
    print("PART (e) — Least Squares Reconstruction")
    print("="*60)

    for result in results:
        name = result["name"]
        X_true = result["original"]

        for case in ["kernels1", "kernels2"]:
            print(f"\n  === {name} — {case} ===")

            A_l, A_r = result[case]
            B = result["blurred1"] if case == "kernels1" else result["blurred2"]

            start = time.time()
            X_ls = reconstruct_least_squares(B, A_l, A_r)
            elapsed = time.time() - start

            err = np.linalg.norm(X_ls - X_true, "fro") / np.linalg.norm(X_true, "fro")

            print(f"  LS :")
            print(f"     Time: {elapsed:.3f} sec")
            print(f"     Relative error: {err:.3e}")
            print(f"     cond(A_l)={np.linalg.cond(A_l):.2e}, cond(A_r)={np.linalg.cond(A_r):.2e}")

            plt.imsave(
                f"blurred_results/{name}_{case}_reconstructed_LS.png",
                np.clip(X_ls, 0, 1),
                cmap="gray"
            )

    print("\nLeast-squares reconstruction completed.")
analyze_least_squares(results)

# ============================================================(PSNR)============================================================
import numpy as np
import os
import math
import time

def psnr_from_arrays(X_true, X_rec):
    if X_true.shape != X_rec.shape:

        raise ValueError("Shape mismatch for PSNR")
    mse = np.linalg.norm(X_rec - X_true, 'fro') ** 2
    if mse == 0:
        return float('inf')
    n = X_true.shape[0]
    return 10 * np.log10((n ** 2) / mse)

def compute_and_save_all_psnr(results, out_dir="blurred_results"):
    os.makedirs(out_dir, exist_ok=True)
    lines = []
    header = "image,case,method,psnr_db\n"
    lines.append(header)

    print("\nComputing PSNR for all methods\n")
    print("{:20s} {:10s} {:15s} ".format("image", "case", "method", "PSNR(dB)"))
    print("-" * 80)

    for res in results:
        name = res["name"]
        X_true = res["original"]

        for case in ["kernels1", "kernels2"]:
            A_l, A_r = res[case]
            B = res["blurred1"] if case == "kernels1" else res["blurred2"]

            # 1) LU
            try:
                X_lu, t_lu = reconstruct_LU(B, A_l, A_r)
                p_lu = psnr_from_arrays(X_true, X_lu)

                print("{:20s} {:10s} {:15s} {:10.2f}".format(
                    name, case, "LU", p_lu))
                lines.append(f"{name},{case},LU,{p_lu:.6f}\n")
            except Exception as e:
                print(f"{name:20s} {case:10s} {'LU':15s} {'FAILED':>10}")
                print(f"LU failed for {name} {case}: {e}")
                lines.append(f"{name},{case},LU,N/A\n")

            # 2) QR
            try:
                X_qr, t_qr, info_qr = reconstruct_QR(B, A_l, A_r)
                p_qr = psnr_from_arrays(X_true, X_qr)

                print("{:20s} {:10s} {:15s} {:10.2f}".format(
                    name, case, "QR", p_qr))
                lines.append(f"{name},{case},QR,{p_qr:.6f}\n")
            except Exception as e:
                print(f"{name:20s} {case:10s} {'QR':15s} {'FAILED':>10}")
                print(f"QR failed for {name} {case}: {e}")
                lines.append(f"{name},{case},QR,N/A\n")

            # 3) Householder
            try:
                X_hh, t_hh, info_hh = reconstruct_householder(B, A_l, A_r)
                p_hh = psnr_from_arrays(X_true, X_hh)

                print("{:20s} {:10s} {:15s} {:10.2f}".format(
                    name, case, "Householder", p_hh))
                lines.append(f"{name},{case},Householder,{p_hh:.6f}\n")
            except Exception as e:
                print(f"{name:20s} {case:10s} {'Householder':15s} {'FAILED':>10}")
                print(f"Householder failed for {name} {case}: {e}")
                lines.append(f"{name},{case},Householder,N/A\n")

            # 4) LS
            try:
                X_ls = reconstruct_least_squares(B, A_l, A_r)
                p_ls = psnr_from_arrays(X_true, X_ls)

                print("{:20s} {:10s} {:15s} {:10.2f}".format(
                    name, case, "LS", p_ls))
                lines.append(f"{name},{case},LS_no_reg,{p_ls:.6f}\n")
            except Exception as e:
                print(f"{name:20s} {case:10s} {'LS':15s} {'FAILED':>10}")
                print(f"LS failed for {name} {case}: {e}")
                lines.append(f"{name},{case},LS,N/A\n")

    outfn = os.path.join(out_dir, "psnr_all_methods.txt")
    with open(outfn, "w") as f:
        f.writelines(lines)

    print(f"\nSaved PSNR summary to {outfn}")

compute_and_save_all_psnr(results)