use cek::{Expr, normalize};

fn main() {
    let expr = Expr::App(
        Box::new(Expr::Lam(Box::new(Expr::Lam(Box::new(Expr::Var(1)))))),
        Box::new(Expr::Lam(Box::new(Expr::Var(0)))),
    );

    let result = normalize(expr);

    println!("{result:#?}");
}
