#!/usr/bin/env python3
"""
🍔 汉堡基金 v2 客观打分引擎 (MVP)
输入股票代码, 用本地D盘数据计算客观量化层的各项分数。
覆盖: 西蒙斯全因子 + 巴菲特ROE/毛利/估值 + 伊坎估值压缩 + 部分风控(流动性)。
缺失数据(风控财务比率/商誉等)标注"待sina深度财务", 不硬凑。

用法: python hamburger_score.py 600026 [600026.SH | 000001]
数据依赖: D:/HermesFiles/data/ashare/ (all_daily_data_adj.pkl, quarterly_financials_v2.csv, monthly_valuation.csv, stock_list.csv)
"""
import pandas as pd, numpy as np, sys, os, warnings
warnings.filterwarnings('ignore')

BASE = r'D:/HermesFiles/data/ashare'
DAILY = os.path.join(BASE, 'all_daily_data_adj.pkl')
FIN   = os.path.join(BASE, 'quarterly_financials_v2.csv')
VAL   = os.path.join(BASE, 'monthly_valuation.csv')
STOCK = os.path.join(BASE, 'stock_list.csv')

# 行业合理 PE/PB 区间 (v2 §2.2)
IND_PE = {'消费':(20,30),'医药':(20,30),'科技':(30,50),'金融':(5,10),
          '周期':(8,15),'资源':(8,15),'公用':(10,15),'默认':(15,30)}
IND_PB = {'消费':(3,5),'医药':(3,5),'科技':(5,10),'金融':(0.5,1.0),
          '周期':(1,2),'资源':(1,2),'公用':(1,1.5),'默认':(2,5)}

def load_daily():
    with open(DAILY,'rb') as f:
        import pickle; d = pickle.load(f)
    if isinstance(d, dict):
        return {k.lower(): v for k, v in d.items()}
    return d

def get_series(daily, code):
    code = code.lower()
    if isinstance(daily, dict):
        for k, v in daily.items():
            if str(k).lower().split('.')[0].zfill(6) == code:
                return v
        return None
    if isinstance(daily, pd.DataFrame):
        if isinstance(daily.index, pd.MultiIndex):
            try:
                codes = [str(x).lower().split('.')[0] for x in daily.index.get_level_values(0).unique()]
                for i, c in enumerate(codes):
                    if c.zfill(6) == code:
                        return daily.xs(daily.index.get_level_values(0).unique()[i])
            except Exception:
                pass
        else:
            if 'code' in daily.columns:
                d = daily[daily['code'].astype(str).str.zfill(6)==code]
                if not d.empty: return d
    return None

def norm(s):
    return max(0.0, min(10.0, float(s)))

def simons(df):
    if df is None or len(df) < 260:
        return None
    df = df.sort_values('trade_date').reset_index(drop=True)
    close = df['adj_close'].astype(float)
    vol   = df['vol'].astype(float)
    ma20, ma60, ma250 = close.rolling(20).mean(), close.rolling(60).mean(), close.rolling(250).mean()
    last = close.iloc[-1]
    t = 0
    if last > ma60.iloc[-1]: t += 3
    if ma20.iloc[-1] > ma60.iloc[-1]: t += 3
    if not np.isnan(ma250.iloc[-1]) and last > ma250.iloc[-1]: t += 2
    if last >= close.iloc[-20:].max() * 0.95: t += 2
    m = (last / close.iloc[-61] - 1) * 100
    mom = 10 if m > 10 else (7 if m >= 0 else (4 if m >= -10 else 2))
    brk = 5
    if not np.isnan(ma250.iloc[-1]) and last > ma250.iloc[-1] and vol.iloc[-5:].mean() > 1.5 * vol.iloc[-60:].mean():
        brk = 10
    elif last >= close.iloc[-60:].max() * 0.98:
        brk = 7
    elif last < ma60.iloc[-1]:
        brk = 2
    delta = close.diff()
    up = delta.clip(lower=0).rolling(14).mean(); down = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - 100 / (1 + up / (down + 1e-9))
    rev = 2
    if rsi.iloc[-1] < 30 and close.iloc[-1] > close.iloc[-3]: rev = 10
    elif (last / close.iloc[-21] - 1) < -0.15 and close.iloc[-1] > close.iloc[-2]: rev = 7
    elif rsi.iloc[-1] > 30: rev = 4
    std = close.rolling(20).std(); mid = close.rolling(20).mean()
    upb, lwb = mid + 2*std, mid - 2*std
    ch = 5
    if last > mid.iloc[-1]: ch = 10
    elif last > upb.iloc[-1]: ch = 6
    elif last < lwb.iloc[-1]: ch = 2
    fac = (t + mom + brk + rev + ch) / 5
    vr = vol.iloc[-5:].mean() / (vol.iloc[-60:].mean() + 1e-9)
    vscore = 10 if 1.5 <= vr <= 2.0 else (6 if vr > 2.0 else (5 if vr >= 0.5 else 2))
    return {'趋势': norm(t), '动量': norm(mom), '突破': norm(brk), '反转': norm(rev),
            '通道': norm(ch), '量比': round(vr,2), '量价': norm(vscore),
            'simons': round(fac*0.7 + vscore*0.3, 2),
            'n_days': len(df), 'last_close': round(last,2), 'mom60pct': round(m,2)}

def buffett_fin(code, fin, val, stock):
    f = fin[fin['ts_code'].astype(str).str.zfill(6) == code].sort_values('report_date') if fin is not None else None
    roe = fcf = gm = None
    if f is not None and not f.empty:
        roes = f['roe'].dropna().tail(5)
        roe = roes.mean() if len(roes) else None
        ocf = f['ocf_per_share'].dropna().tail(1)
        fcf = ocf.iloc[0] if len(ocf) else None
        gms = f['gross_margin'].dropna().tail(4)
        gm = gms.mean() if len(gms) else None
    v = val[val['ts_code'].astype(str).str.zfill(6) == code].sort_values('month') if val is not None else None
    pe_now = pb_now = pe_med = None
    if v is not None and not v.empty:
        pes = v['pe'].replace([np.inf,-np.inf], np.nan).dropna()
        if not pes.empty:
            pe_now = pes.iloc[-1]; pe_med = pes.median()
        pbs = v['pb'].replace([np.inf,-np.inf], np.nan).dropna()
        if not pbs.empty: pb_now = pbs.iloc[-1]
    ind = '默认'
    if stock is not None and not stock.empty:
        s = stock[stock['ts_code'].astype(str).str.zfill(6) == code]
        if not s.empty:
            ind = s['industry'].fillna('').iloc[0]
            for cat in ['消费','医药','科技','金融','周期','资源','公用']:
                if cat in str(ind): ind = cat; break
    return {'roe': round(roe,2) if roe is not None else None,
            'fcf_ocf': round(fcf,3) if fcf is not None else None,
            'gross_margin': round(gm,2) if gm is not None else None,
            'pe_now': round(pe_now,2) if pe_now is not None else None,
            'pb_now': round(pb_now,2) if pb_now is not None else None,
            'pe_med': round(pe_med,2) if pe_med is not None else None,
            'industry': ind}

def icahn(v, code):
    if v is None or v.empty: return None
    vv = v[v['ts_code'].astype(str).str.zfill(6) == code].replace([np.inf,-np.inf], np.nan)
    pes = vv['pe'].dropna()
    if pes.empty: return None
    pe_now, pe_med = pes.iloc[-1], pes.median()
    if pe_med <= 0: return None
    ratio = pe_now / pe_med
    score = 10 if ratio < 0.7 else (6 if ratio <= 1.3 else 3)
    return {'pe_now': round(pe_now,2), 'pe_med': round(pe_med,2),
            '压缩比': round(ratio,2), '估值修复分': norm(score)}

def liquidity(stock, code):
    if stock is None or stock.empty: return None
    s = stock[stock['ts_code'].astype(str).str.zfill(6) == code]
    if s.empty: return None
    mv = s['circ_mv'].fillna(s['total_mv']).iloc[0]
    mv_yi = mv / 1e8
    sc = 10 if mv_yi > 100 else (7 if mv_yi > 30 else (3 if mv_yi > 5 else 2))
    return {'流通市值亿': round(mv_yi,1), '流动性分': norm(sc)}

def main(code):
    code = code.split('.')[0].zfill(6)
    print(f"\n🍔 汉堡基金 v2 · 客观打分  [{code}]\n{'='*50}")
    daily = load_daily()
    fin = pd.read_csv(FIN, dtype={'ts_code':str}) if os.path.exists(FIN) else None
    val = pd.read_csv(VAL, dtype={'ts_code':str}) if os.path.exists(VAL) else None
    stock = pd.read_csv(STOCK, dtype={'ts_code':str}) if os.path.exists(STOCK) else None
    df = get_series(daily, code)
    s = simons(df)
    b = buffett_fin(code, fin, val, stock)
    ic = icahn(val, code)
    liq = liquidity(stock, code)
    print("◆ 西蒙斯 (20%):")
    if s: print(f"  趋势{s['趋势']} 动量{s['动量']} 突破{s['突破']} 反转{s['反转']} 通道{s['通道']} | 量比{s['量比']} 量价{s['量价']}")
    else: print("  日线数据不足(<260日)")
    print(f"  动量60日:{s['mom60pct']}% | 日线{s['n_days']}根 | 收盘{s['last_close']}" if s else "")
    print(f"  → 西蒙斯客观分: {s['simons'] if s else 'N/A'}")
    print("◆ 巴菲特财务+估值 (客观部分):")
    if b:
        print(f"  ROE {b['roe']} | 毛利率 {b['gross_margin']} | OCF/股 {b['fcf_ocf']} | PE {b['pe_now']}(中位{b['pe_med']}) | PB {b['pb_now']} | 行业[{b['industry']}]")
        roe_s = 10 if (b['roe'] or 0) > 20 else (8 if (b['roe'] or 0) > 15 else (6 if (b['roe'] or 0) > 10 else 3))
        print(f"  → ROE分{roe_s} (完整巴菲特分需护城河主观项)")
    print("◆ 伊坎估值压缩:")
    if ic: print(f"  当前PE {ic['pe_now']} vs 历史中位 {ic['pe_med']} → 压缩比 {ic['压缩比']} → 估值修复分 {ic['估值修复分']}")
    else: print("  估值历史数据不足")
    print("◆ 风控-流动性:")
    if liq: print(f"  流通市值 {liq['流通市值亿']}亿 → 流动性分 {liq['流动性分']}")
    else: print("  市值数据不足")
    print("\n⚠️ 风控财务比率(负债率/商誉/流动比率)与护城河/管理层/催化剂/芒格为主观项, 需sina深度财务+LLM定性判断, 见SKILL.md。")
    print("⚠️ 本引擎为客观层MVP; 决策分级需主观层合成后按§五执行。")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("用法: python hamburger_score.py <代码>"); sys.exit(1)
    main(sys.argv[1])
