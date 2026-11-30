/// A lambda calculus expression using de Bruijn indices.
///
/// A variable's index counts the number of binders between its occurrence
/// and its corresponding lambda, starting at zero for the nearest binder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expr {
    /// A variable identified by its de Bruijn index.
    Var(usize),

    /// A lambda abstraction containing its body.
    Lam(Box<Expr>),

    /// An application of a function to an argument.
    App(Box<Expr>, Box<Expr>),
}

/// An environment containing bindings for variables.
///
/// Bindings are ordered from newest to oldest, so index zero refers to
/// the most recently introduced binding.
#[derive(Clone, Debug, Default)]
struct Env(Vec<Binding>);

/// A binding stored in an environment.
#[derive(Clone, Debug)]
enum Binding {
    /// An unevaluated argument together with its environment.
    ///
    /// It is only reduced when the corresponding variable is accessed.
    Thunk(Closure),

    /// A lambda whose body is currently being normalized. It is an
    /// unknown variable, identified by its level: the number of lambdas
    /// that were already being normalized when it was introduced.
    Neutral(usize),
}

/// An expression together with the environment in which it was defined.
#[derive(Clone, Debug)]
struct Closure {
    /// The expression to reduce.
    expression: Expr,

    /// The lexical environment belonging to the expression.
    environment: Env,
}

/// The current operation performed by the machine.
#[derive(Debug)]
enum Control {
    /// Reduce an expression to its normal form, in the current environment.
    Eval(Expr),

    /// Hand an expression that is already in normal form to the
    /// continuation.
    Return(Expr),
}

/// The continuation describing the remaining computation.
///
/// Every variant except `Done` contains the next continuation as its
/// final field.
#[derive(Debug)]
enum Kont {
    /// The end of the continuation chain.
    Done,

    /// The expression being reduced is in function position, and this
    /// argument is waiting for it.
    ///
    /// If the function is a lambda, the argument is bound to it (beta
    /// step). If the function turns out to be stuck on an unknown
    /// variable, the argument is normalized and attached to it.
    Apply(Closure, Box<Kont>),

    /// A stuck function in normal form is waiting for its argument to
    /// be normalized.
    AppArgument(Expr, Box<Kont>),

    /// A lambda body is being normalized. Once it is done, the lambda
    /// is rebuilt around it.
    ///
    /// The number is the depth outside of this lambda, which is restored
    /// when the lambda is rebuilt.
    Lam(usize, Box<Kont>),
}

/// A CEK machine that computes beta-normal forms using normal-order
/// reduction.
///
/// There is no intermediate value form. Every expression handed to the
/// continuation is already in normal form.
#[derive(Debug)]
struct Machine {
    /// The operation currently being performed.
    control: Control,

    /// The currently active environment.
    environment: Env,

    /// The continuation describing the remaining computation.
    continuation: Kont,

    /// The number of lambdas currently being normalized.
    ///
    /// It turns an unknown variable's level back into a de Bruijn index.
    /// Each `Kont::Lam` frame stores the depth outside of its lambda, so
    /// leaving the lambda restores it.
    depth: usize,
}

impl Machine {
    /// Runs the machine until the expression is fully normalized.
    ///
    /// - A lambda that has an argument waiting is a beta step.
    /// - Any other lambda is normalized under its binder, using a fresh
    ///   unknown variable for it.
    /// - If a stuck function has an argument waiting, the argument is
    ///   normalized as well.
    ///
    /// Arguments are passed lazily, so unused arguments are never
    /// reduced.
    ///
    /// The expression must be closed. An unbound variable causes a panic.
    fn run(mut self) -> Expr {
        loop {
            match self.control {
                Control::Eval(expression) => match expression {
                    Expr::Var(index) => match self.environment.0.get(index).cloned() {
                        Some(Binding::Neutral(level)) => {
                            // An unknown variable is in normal form already.
                            self.control = Control::Return(Expr::Var(self.depth - level - 1));
                        }

                        Some(Binding::Thunk(closure)) => {
                            // Force the thunk in its own environment. The
                            // continuation stays as it is, because the
                            // thunk's result takes the variable's place.
                            self.environment = closure.environment;
                            self.control = Control::Eval(closure.expression);
                        }

                        None => panic!("unbound variable: {index}"),
                    },

                    Expr::Lam(body) => match self.continuation {
                        Kont::Apply(argument, next) => {
                            // Beta step: bind the argument lazily and
                            // reduce the body.
                            self.environment.0.insert(0, Binding::Thunk(argument));
                            self.continuation = *next;
                            self.control = Control::Eval(*body);
                        }

                        other => {
                            // Nothing is applied to this lambda, so
                            // normalize its body under the binder.
                            self.environment.0.insert(0, Binding::Neutral(self.depth));
                            self.continuation = Kont::Lam(self.depth, Box::new(other));
                            self.depth += 1;
                            self.control = Control::Eval(*body);
                        }
                    },

                    Expr::App(function, argument) => {
                        // Keep the argument lazy and reduce the function.
                        self.continuation = Kont::Apply(
                            Closure {
                                expression: *argument,
                                environment: self.environment.clone(),
                            },
                            Box::new(self.continuation),
                        );
                        self.control = Control::Eval(*function);
                    }
                },

                Control::Return(expression) => match self.continuation {
                    Kont::Done => return expression,

                    Kont::Apply(argument, next) => {
                        // The function is stuck on an unknown variable
                        // (a lambda would have consumed the argument
                        // already), so the argument is never going to be
                        // used. Normalize it in its own environment.
                        self.environment = argument.environment;
                        self.continuation = Kont::AppArgument(expression, next);
                        self.control = Control::Eval(argument.expression);
                    }

                    Kont::AppArgument(function, next) => {
                        self.continuation = *next;
                        self.control = Control::Return(Expr::App(
                            Box::new(function),
                            Box::new(expression),
                        ));
                    }

                    Kont::Lam(outer_depth, next) => {
                        self.depth = outer_depth;
                        self.continuation = *next;
                        self.control = Control::Return(Expr::Lam(Box::new(expression)));
                    }
                },
            }
        }
    }
}

impl Expr {
    /// Computes the beta-normal form using normal-order reduction.
    ///
    /// Arguments are passed lazily, so unused arguments are never
    /// reduced, but reduction still continues under lambdas and inside
    /// the arguments of stuck applications.
    ///
    /// The expression must be closed. An unbound variable causes a panic.
    pub fn normalize(self) -> Expr {
        Machine {
            control: Control::Eval(self),
            environment: Env::default(),
            continuation: Kont::Done,
            depth: 0,
        }
        .run()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn var(index: usize) -> Expr {
        Expr::Var(index)
    }

    fn lam(body: Expr) -> Expr {
        Expr::Lam(Box::new(body))
    }

    fn app(function: Expr, argument: Expr) -> Expr {
        Expr::App(Box::new(function), Box::new(argument))
    }

    #[test]
    fn normalize_applied_lambda() {
        // (\x. \y. x) (\z. z)  ==>  \y. \z. z
        let expression = app(lam(lam(var(1))), lam(var(0)));
        let expected = lam(lam(var(0)));

        assert_eq!(expression.normalize(), expected);
    }

    #[test]
    fn normalize_inside_lambda() {
        // \x. (\y. y) x  ==>  \x. x
        let expression = lam(app(lam(var(0)), var(0)));
        let expected = lam(var(0));

        assert_eq!(expression.normalize(), expected);
    }

    #[test]
    fn preserve_neutral_application() {
        // \x. x x  is already normal
        let expression = lam(app(var(0), var(0)));

        assert_eq!(expression.clone().normalize(), expression);
    }

    #[test]
    fn normalize_nested_lambdas() {
        // \x. \y. (\z. z) x  ==>  \x. \y. x
        let expression = lam(lam(app(lam(var(0)), var(1))));
        let expected = lam(lam(var(1)));

        assert_eq!(expression.normalize(), expected);
    }

    #[test]
    fn normalize_neutral_argument() {
        // \f. f ((\x. x) f)  ==>  \f. f f
        let expression = lam(app(var(0), app(lam(var(0)), var(0))));
        let expected = lam(app(var(0), var(0)));

        assert_eq!(expression.normalize(), expected);
    }

    #[test]
    fn normalize_neutral_spine() {
        // \f. \x. f ((\y. y) x) ((\y. y) f)  ==>  \f. \x. f x f
        let id = || lam(var(0));
        let expression = lam(lam(app(
            app(var(1), app(id(), var(0))),
            app(id(), var(1)),
        )));
        let expected = lam(lam(app(app(var(1), var(0)), var(1))));

        assert_eq!(expression.normalize(), expected);
    }

    #[test]
    fn normalize_lambda_inside_argument() {
        // \f. f (\x. (\y. y) x)  ==>  \f. f (\x. x)
        let expression = lam(app(var(0), lam(app(lam(var(0)), var(0)))));
        let expected = lam(app(var(0), lam(var(0))));

        assert_eq!(expression.normalize(), expected);
    }

    #[test]
    fn normalize_church_two_applied_to_identity() {
        // (\f. \x. f (f x)) (\y. y)  ==>  \x. x
        let two = lam(lam(app(var(1), app(var(1), var(0)))));
        let expression = app(two, lam(var(0)));
        let expected = lam(var(0));

        assert_eq!(expression.normalize(), expected);
    }

    #[test]
    fn unused_divergent_argument() {
        // (\x. \y. y) omega  ==>  \y. y
        let omega_half = || lam(app(var(0), var(0)));
        let omega = app(omega_half(), omega_half());

        let expression = app(lam(lam(var(0))), omega);
        let expected = lam(var(0));

        assert_eq!(expression.normalize(), expected);
    }
}
