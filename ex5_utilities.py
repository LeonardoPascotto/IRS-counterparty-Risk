import numpy as np
import pandas as pd
import datetime as dt
from typing import Tuple, List

from scipy.integrate import quad
from datetime import timedelta

from ex1_utilities import (
    get_discount_factor_by_zero_rates_linear_interp,
    year_frac_act_x,
)

def affine_trick(
    t: dt.datetime,
    pricing_grid: List[dt.datetime],
    a: float,
    sigma: float,
    discount_factors: pd.Series,
    dates: List[dt.datetime],
) -> Tuple[pd.Series, pd.Series]:
    """
    Computes A(t, t_j) and C(t, t_j) for the Hull-White model.
    Outputs are used to compute bond prices as B(t, t_j) = A(t, t_j) * exp(-C(t, t_j) * x(t)).
    """
    A = pd.Series(index=pricing_grid)
    C = pd.Series(index=pricing_grid)
    t0 = dates[0]

    for idx, sim_date in enumerate(pricing_grid):
        
        if sim_date > t:
            tau = sim_date
            B_UP = get_discount_factor_by_zero_rates_linear_interp(t0, tau, dates, discount_factors)
            B_DOWN = get_discount_factor_by_zero_rates_linear_interp(t0, t, dates, discount_factors)
            
            # Compute C(t, T)
            lag_tau_s = max((tau - t).days / 360, 1e-15)  # Ensure positivity
            C[sim_date] = (1 - np.exp(-a * lag_tau_s)) / a

            # Compute A(t, T)
            lag_tau_t0 = (tau - t0).days / 360
            lag_s_t0 = (t - t0).days / 360
            lag_tau_s = (tau - t).days / 360
            integral = (sigma**2 / (a**3)) * (
                3/2 - 2 * np.exp(-a * lag_tau_s) + 
                2 * np.exp(-a * (lag_tau_t0)) + 
                0.5 * np.exp(-2 * a * lag_tau_s) - 
                0.5*np.exp(-2 * a * (lag_tau_t0)) -
                2*np.exp(-a * (lag_s_t0)) +
                0.5 * np.exp(-2 * a * (lag_s_t0)) 
            )
            A[sim_date] = (B_UP / B_DOWN) * np.exp(-0.5 * integral)
        else:
            A[sim_date] = 0
            C[sim_date] = 0
    return A, C

# Helper function (assuming it exists or needs to be defined)
def day_count_fractions(dates, dcc="30/360"):
    """
    Compute day count fractions between dates using 30/360 convention.
    
    Args:
        dates (list): List of datetime objects.
        dcc (str): Day count convention ("30/360" or "ACT/360").
        
    Returns:
        list: Day count fractions between consecutive dates.
    """
    fractions = []
    
    for i in range(len(dates) - 1):
        date1 = dates[i]
        date2 = dates[i + 1]
        
        if dcc == "30/360":
            # Extract day, month, year for both dates
            d1, m1, y1 = date1.day, date1.month, date1.year
            d2, m2, y2 = date2.day, date2.month, date2.year
            
            # Adjust D1 if it's 31
            if d1 == 31:
                d1 = 30
            
            # Adjust D2 if it's 31 and D1 is 30 or 31
            if d2 == 31 and d1 >= 30:
                d2 = 30
            # Adjust for February end case
            elif m2 == 2 and date2 == (date2.replace(day=1) + timedelta(days=32)).replace(day=1) - timedelta(days=1):
                if m1 == 2 and date1 == (date1.replace(day=1) + timedelta(days=32)).replace(day=1) - timedelta(days=1):
                    d2 = 30
            
            # Compute days
            days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
            fraction = days / 360
        else:  # Fallback to ACT/360
            days = (date2 - date1).days
            fraction = days / 360
        
        fractions.append(fraction)
    
    return fractions

def compute_irs_cash_flows(
    today,
    expiry,
    fixed_freq,
    float_freq,
    notional,
    swap_rate,
    dates,
    discounts,
    fixed_leg_payment_dates=None,
    float_leg_payment_dates=None,
):
    """
    Compute IRS fixed and floating leg cash flows.

    Args:
        today (datetime): Valuation date.
        expiry (datetime): Swap maturity date.
        fixed_freq (str): Fixed leg payment frequency (e.g., '3M', '6M', '1Y').
        float_freq (str): Floating leg payment frequency (e.g., '3M', '6M').
        notional (float): Swap notional amount.
        swap_rate (float): Fixed swap rate (e.g., 0.025 for 2.5%).
        dates (list): Dates for the discount curve.
        discounts (list): Discount factors corresponding to `dates`.
        fixed_leg_payment_dates (list, optional): Precomputed fixed leg schedule.
        float_leg_payment_dates (list, optional): Precomputed floating leg schedule.

    Returns:
        dict: {
            'fixed_leg_dates': list of payment dates (fixed leg),
            'fixed_leg_cash_flows': list of cash flows (fixed leg),
            'float_leg_dates': list of payment dates (floating leg),
            'float_leg_cash_flows': list of cash flows (floating leg),
            'fixed_leg_pv': present value of fixed leg,
            'float_leg_pv': present value of floating leg,
            'net_pv': net present value (fixed - floating)
        }
    """
    # Generate payment schedules if not provided
    if fixed_leg_payment_dates is None:
        fixed_leg_payment_dates = date_series(today, expiry, fixed_freq)
    if float_leg_payment_dates is None:
        float_leg_payment_dates = date_series(today, expiry, float_freq)

    # Compute discount factors for payment dates
    fixed_discounts = [
        get_discount_factor_by_zero_rates_linear_interp(today, date, dates, discounts)
        for date in fixed_leg_payment_dates[1:]
    ]
    float_discounts = [
        get_discount_factor_by_zero_rates_linear_interp(today, date, dates, discounts)
        for date in float_leg_payment_dates[1:]
    ]

    # Compute day count fractions (assuming ACT/360 for simplicity; adjust as needed)
    fixed_day_counts = day_count_fractions(fixed_leg_payment_dates, dcc="30/360")
    float_day_counts = day_count_fractions(float_leg_payment_dates, dcc="ACT/360")

    # Fixed leg cash flows = Notional * Swap Rate * Day Count Fraction
    fixed_leg_cash_flows = [notional * swap_rate * dcf for dcf in fixed_day_counts]

    # Floating leg cash flows (approximated as forward rates * DCF * Notional)
    float_leg_cash_flows = []
    for i in range(len(float_leg_payment_dates) - 1):
        start_date = float_leg_payment_dates[i]
        end_date = float_leg_payment_dates[i + 1]
        dcf = float_day_counts[i]
        
        # Compute forward rate (Libor approximation)
        df_start = get_discount_factor_by_zero_rates_linear_interp(today, start_date, dates, discounts)
        df_end = get_discount_factor_by_zero_rates_linear_interp(today, end_date, dates, discounts)
        forward_rate = (df_start / df_end - 1) / dcf
        
        float_leg_cash_flows.append(notional * forward_rate * dcf)

    # Compute present values
    fixed_leg_pv = sum(np.array(fixed_leg_cash_flows) * np.array(fixed_discounts))
    float_leg_pv = sum(np.array(float_leg_cash_flows) * np.array(float_discounts))

    return {
        'fixed_leg_dates': fixed_leg_payment_dates[1:],
        'fixed_leg_cash_flows': fixed_leg_cash_flows,
        'float_leg_dates': float_leg_payment_dates[1:],
        'float_leg_cash_flows': float_leg_cash_flows,
        'fixed_leg_pv': fixed_leg_pv,
        'float_leg_pv': float_leg_pv,
        'net_pv': fixed_leg_pv - float_leg_pv,
    }

def compute_mtm_affine(
    irs_cash_flows: np.ndarray,
    A: np.ndarray,
    C: np.ndarray,
    x_t: np.ndarray,
    simulations_num: int,
    sim_date: dt.datetime,
    simulation_grid: List[dt.datetime]
) -> np.ndarray:
    """
    Computes the mark-to-market (MtM) of a swap using the affine trick.
    Args:
        irs_cash_flows: Net cash flows (fixed - floating) as a 1D array.
        A: Annuity factors from `affine_trick`.
        C: Discount exponents from `affine_trick`.
        x_t: Simulated short rates (shape: simulations_num x time_steps).
        swap_type: "RECEIVER" or "PAYER".
    Returns:
        MtM values for each simulated path (shape: simulations_num,).
    """
    # Convert inputs to NumPy and ensure shapes
    irs_cash_flows = np.maximum(np.asarray(irs_cash_flows).flatten(), 1e-10)
    A = np.maximum(np.asarray(A).flatten(), 1e-10)
    C = np.asarray(C).flatten()
    x_t = np.asarray(x_t).reshape(simulations_num, -1)  

    # Log-transform cash flows and compute discounting
    log_cf = np.log(irs_cash_flows * A).reshape(-1, 1)  
    discount_term = -C.reshape(-1, 1) * x_t.T  
    exponent = np.clip(log_cf + discount_term, -700, 700)  

    mtm = np.sum(np.exp(exponent), axis=0)
    if sim_date < simulation_grid[-1]:
        mtm -= 1
    return -1*mtm 
