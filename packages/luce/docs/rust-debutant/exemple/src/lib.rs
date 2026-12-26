use pyo3::prelude::*;

#[pyfunction]
fn gex_one(
    gamma: f64, open_interest: f64, multiplier: f64,
    spot: f64, is_call: bool,
) -> f64 {
    let magnitude = gamma * open_interest * multiplier
        * spot.powi(2) * 0.01;
    if is_call { magnitude } else { -magnitude }
}

#[pyfunction]
fn gamma_bs(
    spot: f64, strike: f64, years: f64,
    sigma: f64, rate: f64, dividend: f64,
) -> Option<f64> {
    if spot <= 0.0 || strike <= 0.0
        || years <= 0.0 || sigma <= 0.0 {
        return None;
    }
    let sqrt_t = years.sqrt();
    let d1 = ((spot / strike).ln()
        + (rate - dividend + 0.5 * sigma.powi(2)) * years)
        / (sigma * sqrt_t);
    let density = (-0.5 * d1.powi(2)).exp()
        / (2.0 * std::f64::consts::PI).sqrt();
    Some((-dividend * years).exp() * density
        / (spot * sigma * sqrt_t))
}

// Each row: gamma, open interest, multiplier, spot, is_call.
type GexRow = (f64, f64, f64, f64, bool);

fn gex_values(rows: &[GexRow]) -> Vec<f64> {
    let mut values = Vec::with_capacity(rows.len());
    for &(gamma, oi, multiplier, spot, is_call) in rows {
        values.push(gex_one(gamma, oi, multiplier, spot, is_call));
    }
    values
}

#[pyfunction]
fn gex_batch(rows: Vec<GexRow>) -> Vec<f64> {
    gex_values(&rows)
}

#[pymodule]
fn dm_rust_demo(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gex_one, m)?)?;
    m.add_function(wrap_pyfunction!(gamma_bs, m)?)?;
    m.add_function(wrap_pyfunction!(gex_batch, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gex_sign_and_batch_order() {
        let rows = vec![
            (0.02, 100.0, 100.0, 50.0, true),
            (0.02, 100.0, 100.0, 50.0, false),
            (0.02, 0.0, 100.0, 50.0, true),
        ];
        assert_eq!(gex_values(&rows), vec![5000.0, -5000.0, 0.0]);
        assert!(gex_values(&[]).is_empty());
    }

    #[test]
    fn gamma_reference_and_expiry() {
        let gamma = gamma_bs(100.0, 100.0, 1.0, 0.2, 0.05, 0.0).unwrap();
        assert!((gamma - 0.018762017345846895).abs() < 1e-12);
        assert_eq!(gamma_bs(100.0, 100.0, 0.0, 0.2, 0.05, 0.0), None);
    }
}
