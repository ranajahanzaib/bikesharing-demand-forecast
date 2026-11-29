use model_runtime::{forecast_parquet, write_forecast};
use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("model-runtime: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if args.len() < 5 || args[0] != "forecast" {
        return Err("usage: model-runtime forecast <demand.parquet> <model.json> <features.json> <forecast.json> [--overwrite]".into());
    }
    if args.len() > 6 || (args.len() == 6 && args[5] != "--overwrite") {
        return Err("the only supported option is --overwrite".into());
    }
    let payload = forecast_parquet(&args[1], &args[2], &args[3])?;
    write_forecast(&args[4], &payload, args.get(5).is_some())?;
    let count = payload["forecasts"].as_array().map_or(0, Vec::len);
    println!("wrote {count} Rust inference forecasts to {}", args[4]);
    Ok(())
}
