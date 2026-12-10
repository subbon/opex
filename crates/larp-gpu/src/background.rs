//! `LARP_D3D12_BACKGROUND` (since 1.3 RC4 the background work is off by
//! default; `=1` leaves the runtime's background work as it is): the D3D12
//! runtime's background processing (the driver
//! compiling shaders again on its "D3D Background Thread"s, for minutes after
//! pipelines were made or loaded, 30 to 150 ms of processor a frame in a
//! traced heavy scene) is switched off for the run with
//! `ID3D12Device6::SetBackgroundProcessingMode`. From dsvk/bandaid
//! (GPL-3.0-or-later), after Darner's `DARNER_D3D12_BACKGROUND`.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK, D3D12_MEASUREMENTS_ACTION_KEEP_ALL, ID3D12Device,
    ID3D12Device6,
};
use windows::core::Interface;

/// Called once the host device is made.
pub(crate) fn at_device(device: &ID3D12Device) {
    if larp_core::switch::on("LARP_D3D12_BACKGROUND") {
        tracing::info!("the runtime's background shader work is left as it is (LARP_D3D12_BACKGROUND=1)");
        return;
    }
    let Ok(device6) = device.cast::<ID3D12Device6>() else {
        tracing::warn!("LARP_D3D12_BACKGROUND: the device has no ID3D12Device6; background work left as it is");
        return;
    };
    // SAFETY: a plain device setting; no event or out value.
    let set = unsafe {
        device6.SetBackgroundProcessingMode(
            D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
            D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
            None,
            None,
        )
    };
    tracing::info!(
        ok = set.is_ok(),
        "the runtime's background shader work is switched off, off by default (LARP_D3D12_BACKGROUND=1 turns it back on)"
    );
}
