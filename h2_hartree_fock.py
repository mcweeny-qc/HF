#!/usr/bin/env python3
"""
H2分子的Hartree-Fock SCF计算程序
使用STO-3G基组，积分值已预先给定
"""

import numpy as np

def h2_hartree_fock_scf():
    """
    H2分子的Hartree-Fock自洽场计算

    基组：STO-3G，每个H原子一个基函数，共2个基函数
    键长：R = 1.4 bohr (0.74 Å)
    """

    print("="*60)
    print("H2分子 Hartree-Fock SCF计算")
    print("基组: STO-3G")
    print("键长: 1.4 bohr")
    print("="*60)
    print()

    # 系统参数
    n_electrons = 2  # H2有2个电子
    n_basis = 2      # 2个基函数（每个H原子一个）

    # 单电子积分矩阵
    # S: 重叠矩阵 (Overlap matrix)
    S = np.array([
        [1.0000, 0.6593],
        [0.6593, 1.0000]
    ])

    # H_core: 核心哈密顿矩阵 (动能 + 核-电子吸引)
    H_core = np.array([
        [-1.1204, -0.9584],
        [-0.9584, -1.1204]
    ])

    # 双电子积分 (ij|kl) 格式
    # 由于对称性，只需要存储唯一的积分值
    # (11|11), (11|12), (11|22), (12|12), (12|22), (22|22)
    eri = np.zeros((n_basis, n_basis, n_basis, n_basis))

    # 填充双电子积分（利用8重对称性）
    def fill_eri(i, j, k, l, value):
        """利用对称性填充双电子积分"""
        indices = [
            (i,j,k,l), (j,i,k,l), (i,j,l,k), (j,i,l,k),
            (k,l,i,j), (l,k,i,j), (k,l,j,i), (l,k,j,i)
        ]
        for idx in indices:
            eri[idx] = value

    # STO-3G H2 (R=1.4 bohr) 的双电子积分
    fill_eri(0, 0, 0, 0, 0.7746)  # (11|11)
    fill_eri(0, 0, 0, 1, 0.4441)  # (11|12)
    fill_eri(0, 0, 1, 1, 0.5697)  # (11|22)
    fill_eri(0, 1, 0, 1, 0.2970)  # (12|12)
    fill_eri(0, 1, 1, 1, 0.4441)  # (12|22)
    fill_eri(1, 1, 1, 1, 0.7746)  # (22|22)

    # 核-核排斥能
    R = 1.4  # bohr
    nuclear_repulsion = 1.0 / R  # 两个质子之间的排斥
    print(f"核-核排斥能: {nuclear_repulsion:.6f} Hartree")
    print()

    # 正交化重叠矩阵 S^(-1/2)
    # 使用对称正交化方法
    s_eigvals, s_eigvecs = np.linalg.eigh(S)
    S_sqrt_inv = s_eigvecs @ np.diag(1.0 / np.sqrt(s_eigvals)) @ s_eigvecs.T

    print("重叠矩阵 S:")
    print(S)
    print()

    print("核心哈密顿矩阵 H_core:")
    print(H_core)
    print()

    # 初始猜测：使用核心哈密顿矩阵
    # 求解 H_core 在正交基下的本征值问题
    F_prime = S_sqrt_inv.T @ H_core @ S_sqrt_inv
    eps, C_prime = np.linalg.eigh(F_prime)
    C = S_sqrt_inv @ C_prime

    # 初始密度矩阵（占据最低的 n_electrons/2 个轨道）
    n_occ = n_electrons // 2
    P = np.zeros((n_basis, n_basis))
    for mu in range(n_basis):
        for nu in range(n_basis):
            for i in range(n_occ):
                P[mu, nu] += 2.0 * C[mu, i] * C[nu, i]

    print("初始密度矩阵 P:")
    print(P)
    print()

    # SCF迭代参数
    max_iter = 50
    conv_threshold = 1e-8

    print("="*60)
    print("开始SCF迭代")
    print("="*60)
    print(f"{'Iter':>4} {'E_electronic':>16} {'E_total':>16} {'ΔE':>14} {'ΔP':>14}")
    print("-"*60)

    E_old = 0.0

    # SCF主循环
    for iteration in range(1, max_iter + 1):
        P_old = P.copy()

        # 构建Fock矩阵
        # F[μ,ν] = H_core[μ,ν] + G[μ,ν]
        # G[μ,ν] = Σ_λσ P[λ,σ] [(μν|λσ) - 0.5*(μλ|νσ)]
        G = np.zeros((n_basis, n_basis))
        for mu in range(n_basis):
            for nu in range(n_basis):
                for lam in range(n_basis):
                    for sig in range(n_basis):
                        G[mu, nu] += P[lam, sig] * (
                            eri[mu, nu, lam, sig] - 0.5 * eri[mu, lam, nu, sig]
                        )

        F = H_core + G

        # 计算电子能量
        E_electronic = 0.0
        for mu in range(n_basis):
            for nu in range(n_basis):
                E_electronic += 0.5 * P[mu, nu] * (H_core[mu, nu] + F[mu, nu])

        E_total = E_electronic + nuclear_repulsion

        # 求解Fock方程 FC = SCε
        # 转换到正交基: F' = S^(-1/2) F S^(-1/2)
        F_prime = S_sqrt_inv.T @ F @ S_sqrt_inv
        eps, C_prime = np.linalg.eigh(F_prime)

        # 转换回原基组
        C = S_sqrt_inv @ C_prime

        # 构建新的密度矩阵
        P = np.zeros((n_basis, n_basis))
        for mu in range(n_basis):
            for nu in range(n_basis):
                for i in range(n_occ):
                    P[mu, nu] += 2.0 * C[mu, i] * C[nu, i]

        # 计算收敛判据
        delta_E = abs(E_total - E_old)
        delta_P = np.max(np.abs(P - P_old))

        print(f"{iteration:4d} {E_electronic:16.10f} {E_total:16.10f} {delta_E:14.2e} {delta_P:14.2e}")

        # 检查收敛
        if delta_E < conv_threshold and delta_P < conv_threshold:
            print("-"*60)
            print(f"SCF收敛！迭代次数: {iteration}")
            print("="*60)
            break

        E_old = E_total
    else:
        print("-"*60)
        print("警告: SCF未收敛！")
        print("="*60)

    print()
    print("="*60)
    print("最终结果")
    print("="*60)
    print(f"电子能量:        {E_electronic:16.10f} Hartree")
    print(f"核-核排斥能:     {nuclear_repulsion:16.10f} Hartree")
    print(f"总能量:          {E_total:16.10f} Hartree")
    print()
    print(f"轨道能量 (Hartree):")
    for i, e in enumerate(eps):
        print(f"  轨道 {i+1}: {e:12.6f}")
    print()

    print("最终分子轨道系数矩阵 C:")
    print(C)
    print()

    print("最终密度矩阵 P:")
    print(P)
    print()

    # 计算偶极矩等其他性质（可选）
    print("="*60)
    print("分析")
    print("="*60)
    print(f"HOMO能量: {eps[0]:.6f} Hartree")
    print(f"LUMO能量: {eps[1]:.6f} Hartree")
    print(f"HOMO-LUMO gap: {(eps[1] - eps[0]):.6f} Hartree = {(eps[1] - eps[0])*27.211:.2f} eV")
    print()

    return E_total, C, P, eps


if __name__ == "__main__":
    E_total, C, P, eps = h2_hartree_fock_scf()

    print()
    print("计算完成！")
    print()
    print("注: 此程序使用STO-3G基组预计算的积分值")
    print("    实际应用中，这些积分需要通过量子化学积分程序计算")
