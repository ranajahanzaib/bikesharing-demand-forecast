use data_preparation::prepare_demand_csv;
use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("data-preparation: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if args.len() < 4 || args[0] != "prepare" {
        return Err("usage: data-preparation prepare <demand.csv> <normalized.parquet> <quality-report.json> [--overwrite]".into());
    }
    if args.len() > 5 || (args.len() == 5 && args[4] != "--overwrite") {
        return Err("the only supported option is --overwrite".into());
    }
    let summary = prepare_demand_csv(&args[1], &args[2], &args[3], args.get(4).is_some())?;
    println!(
        "prepared {} of {} rows ({} invalid, {} duplicate); input sha256 {}",
        summary.output_rows,
        summary.input_rows,
        summary.invalid_rows,
        summary.duplicate_rows,
        summary.input_sha256,
    );
    Ok(())
}
