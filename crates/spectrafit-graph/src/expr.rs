//! Restricted-grammar expression parser & evaluator for tied parameters.
//!
//! This module implements the *scaffolding* for parameter tying via
//! [`ExprEdge`](spectrafit_types::ExprEdge).  The supported grammar is
//! deliberately small:
//!
//! ```text
//! expr    := term (("+" | "-") term)*
//! term    := factor (("*" | "/") factor)*
//! factor  := "-" factor | atom [("^" | "**") factor]
//! atom    := NUMBER | REF | "sqrt" "(" expr ")" | "(" expr ")"
//! REF     := IDENT "." IDENT          # e.g. g1.amplitude
//! ```
//!
//! A power binds more tightly than a sign in front of it and groups from the
//! right: `-a.x^2` is `-(a.x^2)` and `2^3^2` is `2^9`. Its exponent is a constant:
//! an expression without references, calculated once when it is parsed. Other
//! functions (`sin`, `exp`, …) are not part of the grammar.
//!
//! # Domain
//!
//! `sqrt` of a negative number, a negative number to a fractional power and
//! zero to a negative power are errors like a division by zero, never NaN.
//! `sqrt(0)` is 0, but its derivative is infinite; so is that of zero to a power
//! between 0 and 1. A fit cannot take a step from such a point.
//!
//! # Status
//!
//! The parser, AST, evaluator, and dependency-ordering (topological sort with
//! cycle detection) are fully implemented and unit-tested.  The per-iteration
//! evaluation is wired into both solver front-ends via
//! `spectrafit-solver::lm_problem::set_free_and_tied`; end-to-end
//! tied-fit coverage lives in the solver crate
//! (`dispatch::tests::test_tied_amplitude_fit_recovers_ratio`,
//! `test_tied_fit_reduces_free_param_count`).

use std::collections::{BTreeMap, HashMap, HashSet};

use spectrafit_types::{CoreError, SpecErrorKind};

use crate::error::GraphError;
use crate::tie_gradient::{value_and_partials, TieGradients};

// ---------------------------------------------------------------------------
// AST
// ---------------------------------------------------------------------------

/// A binary arithmetic operator in the restricted grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    /// Addition `+`.
    Add,
    /// Subtraction `-`.
    Sub,
    /// Multiplication `*`.
    Mul,
    /// Division `/`.
    Div,
}

/// A function of one operand.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Function {
    /// The square root `sqrt(x)`.
    Sqrt,
    /// The power `x ^ p` with this constant, finite exponent `p`.
    Power(f64),
}

impl Function {
    /// The value at `x`.
    ///
    /// # Errors
    /// [`GraphError::OutsideDomain`] where the function has no real value. NaN
    /// is passed on.
    pub(crate) fn value(self, x: f64) -> Result<f64, GraphError> {
        let outside = |problem| Err(GraphError::OutsideDomain(problem));
        match self {
            Function::Sqrt if x < 0.0 => outside("the square root of a negative number"),
            Function::Sqrt => Ok(x.sqrt()),
            Function::Power(p) if x == 0.0 && p < 0.0 => outside("zero to a negative power"),
            Function::Power(p) if x < 0.0 && p.fract() != 0.0 => {
                outside("a negative number to a fractional power")
            }
            // The bits of `x * x`, whatever the mathematical library.
            Function::Power(2.0) => Ok(x * x),
            Function::Power(p) => Ok(x.powf(p)),
        }
    }

    /// Whether the function has no real value for some operand.
    fn has_domain(self) -> bool {
        match self {
            Function::Sqrt => true,
            Function::Power(p) => p < 0.0 || p.fract() != 0.0,
        }
    }
}

/// Parsed expression abstract syntax tree.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// A numeric literal, e.g. `0.5`.
    Num(f64),
    /// A reference to another node's parameter, `node.param`, or in the expression of a
    /// derived quantity to another one by its `name`.
    Ref {
        /// Source node id (left of the dot), empty for a derived quantity.
        node: String,
        /// Source parameter name (right of the dot).
        param: String,
    },
    /// A binary operation `lhs op rhs`.
    Binary {
        /// Operator.
        op: BinOp,
        /// Left operand.
        lhs: Box<Expr>,
        /// Right operand.
        rhs: Box<Expr>,
    },
    /// Unary negation `-operand`.
    Neg(Box<Expr>),
    /// A function of one operand, `sqrt(operand)` or `operand ^ p`.
    Apply {
        /// The function.
        function: Function,
        /// Its operand.
        operand: Box<Expr>,
    },
}

impl Expr {
    /// The leftmost operand of a chain such as `a + b - c` and the steps that
    /// follow it, in the order they are calculated. The tree of a chain is as
    /// deep as the chain is long; walking it as a list keeps the recursion as
    /// deep as the expression is nested.
    pub(crate) fn chain(&self) -> (&Expr, Vec<(BinOp, &Expr)>) {
        let (mut first, mut steps) = (self, Vec::new());
        while let Expr::Binary { op, lhs, rhs } = first {
            steps.push((*op, rhs.as_ref()));
            first = lhs;
        }
        steps.reverse();
        (first, steps)
    }

    /// Collect every `node.param` reference appearing in this expression as a
    /// flat `"node.param"` key.  Order follows a left-to-right tree walk;
    /// duplicates are preserved (dedupe at the call site if required).
    pub fn references(&self) -> Vec<String> {
        let mut out = Vec::new();
        self.collect_refs(&mut out);
        out
    }

    fn collect_refs(&self, out: &mut Vec<String>) {
        match self {
            Expr::Num(_) => {}
            Expr::Ref { node, param } => out.push(format!("{}.{}", node, param)),
            Expr::Binary { .. } => {
                let (first, steps) = self.chain();
                first.collect_refs(out);
                for (_, rhs) in steps {
                    rhs.collect_refs(out);
                }
            }
            Expr::Neg(inner) | Expr::Apply { operand: inner, .. } => inner.collect_refs(out),
        }
    }

    /// Collect the references inside every divisor of this expression and inside
    /// every operand of a function that is not defined everywhere.
    fn collect_domain_refs(&self, out: &mut Vec<String>) {
        match self {
            Expr::Num(_) | Expr::Ref { .. } => {}
            Expr::Binary { .. } => {
                let (first, steps) = self.chain();
                first.collect_domain_refs(out);
                for (op, rhs) in steps {
                    if op == BinOp::Div {
                        rhs.collect_refs(out);
                    } else {
                        rhs.collect_domain_refs(out);
                    }
                }
            }
            Expr::Apply { function, operand } if function.has_domain() => {
                operand.collect_refs(out);
            }
            Expr::Neg(inner) | Expr::Apply { operand: inner, .. } => {
                inner.collect_domain_refs(out);
            }
        }
    }

    /// Evaluate this expression and its exact partial derivatives with respect
    /// to every `node.param` it references, at a cost linear in its length
    /// (reverse accumulation over the sum, difference, product, quotient and power
    /// rules, the square root and negation).
    ///
    /// The partials are keyed by `"node.param"`; a reference that appears
    /// several times gets the sum of its contributions. The value is computed
    /// by the same operations as [`Expr::eval`], so it equals that result.
    ///
    /// # Errors
    /// As [`Expr::eval`]. A derivative that is infinite, as that of `sqrt` at 0, is
    /// not an error here.
    pub fn eval_with_partials(
        &self,
        values: &HashMap<String, f64>,
    ) -> Result<(f64, BTreeMap<String, f64>), CoreError> {
        value_and_partials(self, values)
    }

    /// Evaluate this expression given a flat `"node.param" -> value` map.
    ///
    /// # Errors
    /// Returns [`CoreError::Eval`] if a referenced key is missing, a division by
    /// zero occurs or a function has no value at its operand.
    pub fn eval(&self, values: &HashMap<String, f64>) -> Result<f64, CoreError> {
        match self {
            Expr::Num(n) => Ok(*n),
            Expr::Ref { node, param } => {
                let key = format!("{}.{}", node, param);
                values
                    .get(&key)
                    .copied()
                    .ok_or_else(|| GraphError::MissingParamKey(key).into())
            }
            Expr::Neg(inner) => Ok(-inner.eval(values)?),
            Expr::Apply { function, operand } => Ok(function.value(operand.eval(values)?)?),
            Expr::Binary { .. } => {
                let (first, steps) = self.chain();
                let mut l = first.eval(values)?;
                for (op, rhs) in steps {
                    let r = rhs.eval(values)?;
                    l = match op {
                        BinOp::Add => l + r,
                        BinOp::Sub => l - r,
                        BinOp::Mul => l * r,
                        BinOp::Div if r == 0.0 => return Err(GraphError::DivisionByZero.into()),
                        BinOp::Div => l / r,
                    };
                }
                Ok(l)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(f64),
    Ident(String),
    Dot,
    Plus,
    Minus,
    Star,
    Slash,
    Power,
    LParen,
    RParen,
}

fn tokenize(src: &str) -> Result<Vec<Token>, CoreError> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            ws if ws.is_whitespace() => {
                i += 1;
            }
            '+' => {
                tokens.push(Token::Plus);
                i += 1;
            }
            '-' => {
                tokens.push(Token::Minus);
                i += 1;
            }
            '*' if chars.get(i + 1) == Some(&'*') => {
                tokens.push(Token::Power);
                i += 2;
            }
            '^' => {
                tokens.push(Token::Power);
                i += 1;
            }
            '*' => {
                tokens.push(Token::Star);
                i += 1;
            }
            '/' => {
                tokens.push(Token::Slash);
                i += 1;
            }
            '(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            '.' => {
                // A leading-dot number (e.g. ".5") is handled in the digit arm;
                // a bare dot here is the node.param separator.
                tokens.push(Token::Dot);
                i += 1;
            }
            d if d.is_ascii_digit() => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                // Optional exponent: 1e-3, 2.5E+4
                if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
                    i += 1;
                    if i < chars.len() && (chars[i] == '+' || chars[i] == '-') {
                        i += 1;
                    }
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let lexeme: String = chars[start..i].iter().collect();
                let n = lexeme
                    .parse::<f64>()
                    .map_err(|_| CoreError::Eval(format!("invalid number literal '{}'", lexeme)))?;
                if n.is_infinite() {
                    return Err(CoreError::Eval(format!(
                        "number literal '{lexeme}' is too large"
                    )));
                }
                tokens.push(Token::Num(n));
            }
            a if a.is_ascii_alphabetic() || a == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let ident: String = chars[start..i].iter().collect();
                tokens.push(Token::Ident(ident));
            }
            other => {
                return Err(CoreError::Eval(format!(
                    "unexpected character '{}' in expression",
                    other
                )));
            }
        }
    }
    Ok(tokens)
}

// ---------------------------------------------------------------------------
// Recursive-descent parser
// ---------------------------------------------------------------------------

/// Most tokens an expression may have. The tree of a long sum is as deep as the
/// sum is long, and copying or dropping it recurses to that depth on a worker
/// thread's stack. A sum of 500 references has 1999 tokens.
const MAX_TOKENS: usize = 2000;

/// Most parentheses, signs and exponents that may be open at once, since each is
/// a level of the parser's recursion.
const MAX_NESTING: usize = 100;

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    nesting: usize,
    /// Whether a name on its own is a reference to a derived quantity.
    names: bool,
}

impl Parser {
    fn new(tokens: Vec<Token>, names: bool) -> Self {
        Parser {
            tokens,
            pos: 0,
            nesting: 0,
            names,
        }
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        let t = self.tokens.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn expect(&mut self, want: &Token) -> Result<(), CoreError> {
        match self.next() {
            Some(ref got) if got == want => Ok(()),
            Some(got) => Err(CoreError::Eval(format!(
                "expected {:?}, found {:?}",
                want, got
            ))),
            None => Err(CoreError::Eval(format!(
                "expected {:?}, found end of input",
                want
            ))),
        }
    }

    // expr := term (("+"|"-") term)*
    fn parse_expr(&mut self) -> Result<Expr, CoreError> {
        let mut node = self.parse_term()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Token::Plus => BinOp::Add,
                Token::Minus => BinOp::Sub,
                _ => break,
            };
            self.next();
            let rhs = self.parse_term()?;
            node = Expr::Binary {
                op,
                lhs: Box::new(node),
                rhs: Box::new(rhs),
            };
        }
        Ok(node)
    }

    // term := factor (("*"|"/") factor)*
    fn parse_term(&mut self) -> Result<Expr, CoreError> {
        let mut node = self.parse_factor()?;
        while let Some(tok) = self.peek() {
            let op = match tok {
                Token::Star => BinOp::Mul,
                Token::Slash => BinOp::Div,
                _ => break,
            };
            self.next();
            let rhs = self.parse_factor()?;
            node = Expr::Binary {
                op,
                lhs: Box::new(node),
                rhs: Box::new(rhs),
            };
        }
        Ok(node)
    }

    /// Enter one more parenthesis, sign or exponent.
    fn open(&mut self) -> Result<(), CoreError> {
        self.nesting += 1;
        if self.nesting > MAX_NESTING {
            return Err(CoreError::Eval(format!(
                "more than {MAX_NESTING} nested parentheses, signs or exponents"
            )));
        }
        Ok(())
    }

    // factor := "-" factor | atom [("^" | "**") factor]
    fn parse_factor(&mut self) -> Result<Expr, CoreError> {
        if self.peek() == Some(&Token::Minus) {
            self.next();
            self.open()?;
            let inner = self.parse_factor()?;
            self.nesting -= 1;
            return Ok(Expr::Neg(Box::new(inner)));
        }
        let base = self.parse_atom()?;
        if self.peek() != Some(&Token::Power) {
            return Ok(base);
        }
        self.next();
        self.open()?;
        let exponent = constant_exponent(&self.parse_factor()?)?;
        self.nesting -= 1;
        Ok(Expr::Apply {
            function: Function::Power(exponent),
            operand: Box::new(base),
        })
    }

    // atom := NUMBER | REF | "sqrt" "(" expr ")" | "(" expr ")"
    fn parse_atom(&mut self) -> Result<Expr, CoreError> {
        match self.next() {
            Some(Token::Num(n)) => Ok(Expr::Num(n)),
            Some(Token::LParen) => self.parse_group(),
            Some(Token::Ident(name)) if self.peek() == Some(&Token::LParen) => {
                if name != "sqrt" {
                    return Err(CoreError::Eval(format!(
                        "unknown function '{name}'; the only one is sqrt"
                    )));
                }
                self.next();
                Ok(Expr::Apply {
                    function: Function::Sqrt,
                    operand: Box::new(self.parse_group()?),
                })
            }
            Some(Token::Ident(name)) if self.names && self.peek() != Some(&Token::Dot) => {
                Ok(Expr::Ref {
                    node: String::new(),
                    param: name,
                })
            }
            Some(Token::Ident(node)) => {
                // A reference MUST be `node.param`: in a tie there are no
                // free-standing symbols.
                self.expect(&Token::Dot)
                    .map_err(|e| without_node(e, &node))?;
                match self.next() {
                    Some(Token::Ident(param)) => Ok(Expr::Ref { node, param }),
                    other => Err(CoreError::Eval(format!(
                        "expected parameter name after '{}.', found {:?}",
                        node, other
                    ))),
                }
            }
            other => Err(CoreError::Eval(format!(
                "unexpected token {:?} while parsing expression",
                other
            ))),
        }
    }

    /// The expression after an opening parenthesis, and the closing one.
    fn parse_group(&mut self) -> Result<Expr, CoreError> {
        self.open()?;
        let inner = self.parse_expr()?;
        self.nesting -= 1;
        self.expect(&Token::RParen)?;
        Ok(inner)
    }
}

/// The error `e` for the name `name` that no dot follows, with the form of a reference.
fn without_node(e: CoreError, name: &str) -> CoreError {
    match e {
        CoreError::Eval(cause) => CoreError::Eval(format!(
            "{cause}: '{name}' alone is no reference; write node.param, for example 'a.{name}'"
        )),
        other => other,
    }
}

/// The value of the exponent `expr`.
///
/// # Errors
/// [`CoreError::Eval`] when it refers to a parameter or has no finite value.
fn constant_exponent(expr: &Expr) -> Result<f64, CoreError> {
    if let Some(reference) = expr.references().first() {
        return Err(CoreError::Eval(format!(
            "the exponent of a power must be a number, but it refers to '{reference}'"
        )));
    }
    let exponent = expr.eval(&HashMap::new())?;
    if exponent.is_finite() {
        Ok(exponent)
    } else {
        Err(CoreError::Eval(
            "the exponent of a power is not a finite number".into(),
        ))
    }
}

/// Parse a restricted-grammar expression string into an [`Expr`] AST.
///
/// # Errors
/// Returns [`CoreError::Eval`] on any lex/parse error, including trailing
/// tokens, unbalanced parentheses, or unsupported syntax, and on an expression
/// that is too long or too deeply nested to walk safely.
pub fn parse(src: &str) -> Result<Expr, CoreError> {
    parse_with(src, false)
}

/// [`parse`] for the expression of a derived quantity, in which a name on its own refers
/// to another derived quantity.
pub(crate) fn parse_derived(src: &str) -> Result<Expr, CoreError> {
    parse_with(src, true)
}

fn parse_with(src: &str, names: bool) -> Result<Expr, CoreError> {
    let tokens = tokenize(src)?;
    if tokens.is_empty() {
        return Err(GraphError::EmptyExpression.into());
    }
    if tokens.len() > MAX_TOKENS {
        return Err(CoreError::Eval(format!(
            "the expression has {} tokens, more than {MAX_TOKENS}",
            tokens.len()
        )));
    }
    let mut parser = Parser::new(tokens, names);
    let expr = parser.parse_expr()?;
    if parser.pos != parser.tokens.len() {
        return Err(GraphError::MalformedExpression(format!(
            "trailing tokens after expression: {:?}",
            &parser.tokens[parser.pos..]
        ))
        .into());
    }
    Ok(expr)
}

// ---------------------------------------------------------------------------
// Dependency-ordered evaluation plan
// ---------------------------------------------------------------------------

/// A single tied-parameter assignment: `target = expr`.
#[derive(Debug, Clone)]
pub struct TiedParam {
    /// Fully-qualified target key `"node.param"`.
    pub target: String,
    /// Parsed right-hand-side expression.
    pub expr: Expr,
}

impl TiedParam {
    /// The value of the tie at `values`, always finite.
    ///
    /// # Errors
    /// As [`finite_tie_value`].
    fn value(&self, values: &HashMap<String, f64>) -> Result<f64, TieFailure> {
        finite_tie_value(&self.target, self.expr.eval(values))
    }
}

/// The value of the tie of `target` from the result of its expression, always
/// finite. Only the end value counts: an overflow inside the expression is an
/// error where it makes the tie infinite or not a number, and none in
/// `1 / (1e308 * 1e308)`, which is 0.
///
/// # Errors
/// The failure of this tie: those of [`Expr::eval`], or a value that is
/// infinite or not a number.
pub(crate) fn finite_tie_value(
    target: &str,
    evaluated: Result<f64, CoreError>,
) -> Result<f64, TieFailure> {
    let cause = match evaluated.map_err(|e| TieFailure::new(target, e))? {
        v if v.is_finite() => return Ok(v),
        v if v.is_nan() => "its value is not a number",
        _ => "its value is infinite",
    };
    Err(TieFailure {
        target: target.to_owned(),
        cause: cause.to_owned(),
    })
}

/// A dependency-ordered plan for evaluating tied parameters.
///
/// `order` lists [`TiedParam`]s such that every target appears *after* all of
/// the tied targets it (transitively) references.  Evaluating the plan in
/// order therefore guarantees each reference resolves to an already-updated
/// value.
#[derive(Debug, Clone, Default)]
pub struct TiedPlan {
    /// Tied assignments in dependency (topological) order.
    pub order: Vec<TiedParam>,
}

impl TiedPlan {
    /// Build a dependency-ordered plan from `(target, expression_src)` pairs.
    ///
    /// # Errors
    /// The first structural problem as [`CoreError::Spec`]: an expression that
    /// does not parse (kind `InvalidExpression`) or a target assigned more than
    /// once (`DuplicateExprTarget`), in input order, then a dependency cycle
    /// (`Cycle`, e.g. `a → b → a`).
    pub fn build<'a, I>(edges: I) -> Result<Self, CoreError>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let (plan, problems) = Self::analyse(edges);
        match problems.into_iter().next() {
            None => Ok(plan),
            Some(problem) => Err(problem.into()),
        }
    }

    /// The plan of the ties that have one, and every structural problem in the
    /// order [`TiedPlan::build`] describes. A target `.name` is a derived quantity
    /// ([`derived_key`](crate::derived_key)). A tie that does not parse or
    /// repeats a target takes no part in the cycle search.
    pub(crate) fn analyse<'a, I>(edges: I) -> (Self, Vec<GraphError>)
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let mut problems: Vec<GraphError> = Vec::new();
        let mut parsed: Vec<TiedParam> = Vec::new();
        let mut target_index: HashMap<String, usize> = HashMap::new();
        for (target, src) in edges {
            let read = if target.starts_with('.') {
                parse_derived(src)
            } else {
                parse(src)
            };
            let expr = match read {
                Ok(expr) => expr,
                Err(e) => {
                    let (target, cause) = (target.to_string(), eval_text(e));
                    problems.push(GraphError::InvalidExpression { target, cause });
                    continue;
                }
            };
            if target_index.contains_key(target) {
                problems.push(GraphError::DuplicateExprTarget(target.to_string()));
                continue;
            }
            target_index.insert(target.to_string(), parsed.len());
            parsed.push(TiedParam {
                target: target.to_string(),
                expr,
            });
        }
        let (order, cycles) = topo_sort(&parsed, &target_index);
        problems.extend(cycles);
        (TiedPlan { order }, problems)
    }

    /// Number of tied parameters in the plan.
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// Whether the plan has no tied parameters.
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Apply the plan in dependency order, mutating `values` in place so that
    /// each tied target is set to its evaluated expression.
    ///
    /// # Errors
    /// Returns [`CoreError::Eval`] with the cause of the first tie that cannot
    /// be evaluated (see [`apply_reporting`](TiedPlan::apply_reporting)); the
    /// targets before it are set.
    pub fn apply(&self, values: &mut HashMap<String, f64>) -> Result<(), CoreError> {
        for tp in &self.order {
            let v = tp.value(values).map_err(|f| CoreError::Eval(f.cause))?;
            values.insert(tp.target.clone(), v);
        }
        Ok(())
    }

    /// Evaluate every tie in dependency order into `values`, never leaving a
    /// target at an earlier value: a tie that cannot be evaluated (a division
    /// by zero, a function outside its domain, a reference to a key absent from
    /// `values`, a value that is infinite or not a number) sets its target to NaN, and a tie depending
    /// on it then fails too. Returns the first tie that failed, `None` when
    /// every target holds a finite value.
    pub fn apply_reporting(&self, values: &mut HashMap<String, f64>) -> Option<TieFailure> {
        let mut first = None;
        for tp in &self.order {
            let v = tp.value(values).unwrap_or_else(|failure| {
                first.get_or_insert(failure);
                f64::NAN
            });
            values.insert(tp.target.clone(), v);
        }
        first
    }

    /// The free parameters (indices into `free`, ascending) that some divisor
    /// of a tie, or the operand of a function not defined everywhere, depends on,
    /// directly or through other ties. Moving any other one cannot make a tie
    /// divide by zero or leave a domain, only overflow.
    pub fn domain_sources(&self, free: &[String]) -> Vec<usize> {
        let mut wanted: HashSet<String> = HashSet::new();
        // Backwards, so that a tie is seen after every tie that refers to it.
        for tied in self.order.iter().rev() {
            let mut refs = Vec::new();
            if wanted.contains(&tied.target) {
                tied.expr.collect_refs(&mut refs);
            } else {
                tied.expr.collect_domain_refs(&mut refs);
            }
            wanted.extend(refs);
        }
        if wanted.is_empty() {
            return Vec::new();
        }
        (0..free.len())
            .filter(|&k| wanted.contains(&free[k]))
            .collect()
    }

    /// The exact gradient of every tied target over the free parameters at
    /// `values` (a flat `"node.param"` map that holds the tied values too),
    /// sparse: `target -> (free key -> ∂target/∂free)`, exact zeros dropped.
    ///
    /// A reference to another tied parameter is chained through that one's
    /// gradient; a reference to a fixed parameter contributes nothing. A target
    /// whose tie, or a tie it chains through, cannot be evaluated is absent. An
    /// entry can be non-finite when the derivative overflows.
    ///
    /// This prepares the plan on every call. To differentiate one plan at many
    /// points, as a solver does, keep a [`TieGradients`].
    pub fn gradients(
        &self,
        values: &HashMap<String, f64>,
        free: &[String],
    ) -> BTreeMap<String, BTreeMap<String, f64>> {
        let named = |g: Vec<(usize, f64)>| g.into_iter().map(|(k, d)| (free[k].clone(), d));
        self.order
            .iter()
            .zip(TieGradients::new(self, free).evaluate(values))
            .filter_map(|(tie, g)| Some((tie.target.clone(), named(g?).collect())))
            .collect()
    }
}

/// A tie that could not be evaluated: its target and the cause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TieFailure {
    /// Fully-qualified target key `"node.param"`.
    pub target: String,
    /// Why the expression failed, e.g. `expr division by zero`, `its value is
    /// infinite` or `missing parameter key 'a.width' in params_flat`.
    pub cause: String,
}

impl TieFailure {
    /// The failure of the tie of `target` with the evaluation error `e`; the
    /// cause is the error text without the `evaluation error: ` prefix.
    fn new(target: &str, e: CoreError) -> Self {
        TieFailure {
            target: target.to_owned(),
            cause: eval_text(e),
        }
    }

    /// The node id and parameter name of the target.
    #[must_use]
    pub fn node_and_param(&self) -> (&str, &str) {
        self.target
            .split_once('.')
            .unwrap_or((self.target.as_str(), ""))
    }

    /// This failure as the specification error of a request whose ties must
    /// evaluate `at` some values (e.g. `"the initial values"`): kind
    /// [`SpecErrorKind::TieEvaluationFailed`], the target's node and
    /// parameter, and the message `<this failure> at <at>`.
    #[must_use]
    pub fn into_spec_error(self, at: &str) -> CoreError {
        let (node, param) = self.node_and_param();
        CoreError::Spec {
            kind: SpecErrorKind::TieEvaluationFailed,
            node: Some(node.to_owned()),
            param: Some(param.to_owned()),
            message: format!("{self} at {at}"),
        }
    }
}

impl std::fmt::Display for TieFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the tie of '{}' cannot be evaluated: {}",
            self.target, self.cause
        )
    }
}

/// The text of an evaluation or parse error without the `evaluation error: `
/// prefix.
fn eval_text(e: CoreError) -> String {
    match e {
        CoreError::Eval(text) => text,
        other => other.to_string(),
    }
}

/// For each tie, the indices of the ties it refers to, each once, in the order
/// of the expression. References to parameters that are not tied are leaves and
/// impose no order.
fn tie_dependencies(
    parsed: &[TiedParam],
    target_index: &HashMap<String, usize>,
) -> Vec<Vec<usize>> {
    parsed
        .iter()
        .map(|tie| {
            let mut seen = HashSet::new();
            tie.expr
                .references()
                .iter()
                .filter_map(|r| target_index.get(r).copied())
                .filter(|&dep| seen.insert(dep))
                .collect()
        })
        .collect()
}

/// DFS topological sort over tied targets: the ties ordered so that
/// dependencies precede dependents, and the first [`GraphError::Cycle`] of each
/// search that meets one. The order is meaningful only without cycles.
/// The stack is explicit, so a long chain of ties cannot exhaust the call stack.
fn topo_sort(
    parsed: &[TiedParam],
    target_index: &HashMap<String, usize>,
) -> (Vec<TiedParam>, Vec<GraphError>) {
    #[derive(Clone, Copy, PartialEq)]
    enum Mark {
        Unvisited,
        InProgress,
        Done,
    }

    let dependencies = tie_dependencies(parsed, target_index);
    let mut marks = vec![Mark::Unvisited; parsed.len()];
    let mut ordered: Vec<TiedParam> = Vec::with_capacity(parsed.len());
    let mut cycles: Vec<GraphError> = Vec::new();
    // Each frame is a tie and the position of its next dependency to visit.
    let mut stack: Vec<(usize, usize)> = Vec::new();

    for start in 0..parsed.len() {
        if marks[start] != Mark::Unvisited {
            continue;
        }
        stack.push((start, 0));
        marks[start] = Mark::InProgress;
        let mut cycle_found = false;

        while let Some(frame) = stack.last_mut() {
            let node = frame.0;
            let Some(&dep) = dependencies[node].get(frame.1) else {
                marks[node] = Mark::Done;
                ordered.push(parsed[node].clone());
                stack.pop();
                continue;
            };
            frame.1 += 1;
            match marks[dep] {
                Mark::Done => {}
                // One cycle per search: the searches share no tie, so the paths
                // together are no longer than the list of ties.
                Mark::InProgress if cycle_found => {}
                Mark::InProgress => {
                    cycle_found = true;
                    let path = stack.iter().map(|&(tie, _)| tie);
                    let cycle = path.skip_while(|&tie| tie != dep).chain([dep]);
                    let keys = cycle.map(|tie| parsed[tie].target.clone()).collect();
                    cycles.push(GraphError::Cycle(keys));
                }
                Mark::Unvisited => {
                    marks[dep] = Mark::InProgress;
                    stack.push((dep, 0));
                }
            }
        }
    }
    (ordered, cycles)
}

// ---------------------------------------------------------------------------
// Tests (real, passing — parser + topo/cycle behaviour)
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;

    /// The longest and the most deeply nested expression the limits allow, used
    /// in every way on half of a worker thread's stack, in any build.
    #[test]
    fn expressions_at_the_limits_fit_a_small_stack() {
        let sum = format!("{}1", "1+".repeat((MAX_TOKENS - MAX_NESTING) / 2 - 1));
        let long = format!("{}{sum}", "-".repeat(MAX_NESTING));
        let nested = format!(
            "{}1{}",
            "1+2*(".repeat(MAX_NESTING),
            ")".repeat(MAX_NESTING)
        );
        let towers = format!("949+{}1", "1^".repeat(MAX_NESTING));
        let roots = format!(
            "949+{}1{}",
            "sqrt(".repeat(MAX_NESTING),
            ")".repeat(MAX_NESTING)
        );
        assert!(parse(&"1^".repeat(MAX_NESTING + 1)).is_err());
        for source in [long, nested, towers, roots] {
            std::thread::Builder::new()
                .stack_size(1 << 20)
                .spawn(move || {
                    let expression = parse(&source).expect("within the limits");
                    let values = HashMap::new();
                    let value = expression.eval(&values).expect("a value");
                    let (same, partials) = expression.eval_with_partials(&values).expect("a value");
                    assert_eq!(same, value);
                    assert!(value >= 949.0 && partials.is_empty());
                    assert_eq!(expression.clone(), expression);
                    assert!(expression.references().is_empty());
                })
                .expect("a thread")
                .join()
                .expect("no overflow");
        }
    }

    /// Precedence and grouping of powers as in Python, both spellings alike.
    #[test]
    fn powers_bind_as_in_python() {
        let values = HashMap::from([("a.x".to_string(), 3.0), ("sqrt.x".to_string(), 7.0)]);
        for (src, want) in [
            ("-a.x^2", -9.0),
            ("(-a.x)**2", 9.0),
            ("2 * a.x ^ 2 / 9", 2.0),
            ("a.x^-1 * 3", 1.0),
            ("2^3^2", 512.0),
            ("(2^3)^2", 64.0),
            ("4^(1/2) + sqrt (16)", 6.0),
            ("sqrt(a.x * 3)^2", 9.0),
            ("sqrt.x", 7.0),
            ("a.x^0", 1.0),
        ] {
            assert_eq!(parse(src).unwrap().eval(&values).unwrap(), want, "{src}");
        }
        assert_eq!(parse("a.x^2").unwrap(), parse("a.x ** 2").unwrap());
        assert_eq!(parse("a.x^2").unwrap().references(), ["a.x"]);
    }

    #[test]
    fn powers_and_functions_the_grammar_does_not_have_are_refused() {
        for (src, cause) in [
            ("2 ^ a.x", "must be a number, but it refers to 'a.x'"),
            ("a.x ^ (1/0)", "division by zero"),
            ("a.x ^ (1e308 * 10)", "not a finite number"),
            ("exp(a.x)", "unknown function 'exp'"),
            ("sqrt(a.x", "expected RParen"),
            ("sqrt()", "unexpected token"),
            ("sqrt", "expected Dot"),
            ("2 * width", "found end of input: 'width' alone is no reference; write node.param, for example 'a.width'"),
            ("a.x ^", "unexpected token None"),
            ("a.x * * 2", "unexpected token"),
        ] {
            let message = parse(src).expect_err(src).to_string();
            assert!(message.contains(cause), "{src}: {message}");
        }
    }

    /// Outside its domain a function is an error that names the operation, never NaN.
    #[test]
    fn outside_the_domain_is_an_error() {
        let values = HashMap::from([("a.x".to_string(), -4.0), ("a.y".to_string(), 0.0)]);
        for (src, cause) in [
            ("sqrt(a.x)", "expr the square root of a negative number"),
            ("a.x^0.5", "expr a negative number to a fractional power"),
            ("a.y^-2", "expr zero to a negative power"),
        ] {
            let plan = TiedPlan::build([("b.x", src)]).unwrap();
            let mut at = values.clone();
            let failure = plan.apply_reporting(&mut at).expect(src);
            assert_eq!(failure.target, "b.x");
            assert_eq!(failure.cause, cause);
            assert!(parse(src).unwrap().eval_with_partials(&values).is_err());
        }
        assert_eq!(parse("sqrt(a.y)").unwrap().eval(&values).unwrap(), 0.0);
        assert_eq!(parse("a.x^3").unwrap().eval(&values).unwrap(), -64.0);
    }

    /// A chain is calculated from left to right, as its tree says.
    #[test]
    fn a_chain_keeps_the_order_of_its_tree() {
        let values = HashMap::from([("a.x".to_string(), 3.0), ("b.x".to_string(), 0.1)]);
        let expression = parse("a.x - b.x - b.x * 7 / a.x / b.x + a.x").unwrap();
        let (a, b) = (3.0, 0.1);
        let expected = ((a - b) - (((b * 7.0) / a) / b)) + a;
        assert_eq!(expression.eval(&values).unwrap(), expected);
        let (value, partials) = expression.eval_with_partials(&values).unwrap();
        assert_eq!(value, expected);
        assert!((partials["a.x"] - (2.0 + 7.0 / 9.0)).abs() < 1e-14);
        assert!((partials["b.x"] + 1.0).abs() < 1e-13);
    }

    #[test]
    fn parse_scaled_reference() {
        // `0.5 * g1.amplitude` → Binary(Mul, Num(0.5), Ref(g1.amplitude))
        let ast = parse("0.5 * g1.amplitude").unwrap();
        let expected = Expr::Binary {
            op: BinOp::Mul,
            lhs: Box::new(Expr::Num(0.5)),
            rhs: Box::new(Expr::Ref {
                node: "g1".to_string(),
                param: "amplitude".to_string(),
            }),
        };
        assert_eq!(ast, expected);
    }

    #[test]
    fn parse_precedence_and_parens() {
        // a.p + b.p * 2  →  add(ref, mul(ref, 2))
        let ast = parse("a.p + b.p * 2").unwrap();
        match ast {
            Expr::Binary {
                op: BinOp::Add,
                rhs,
                ..
            } => assert!(matches!(*rhs, Expr::Binary { op: BinOp::Mul, .. })),
            other => panic!("unexpected AST: {:?}", other),
        }

        // (a.p + b.p) * 2  →  mul(add(...), 2)
        let ast2 = parse("(a.p + b.p) * 2").unwrap();
        assert!(matches!(ast2, Expr::Binary { op: BinOp::Mul, .. }));
    }

    #[test]
    fn eval_arithmetic() {
        let ast = parse("0.5 * g1.amplitude + 1.0").unwrap();
        let mut values = HashMap::new();
        values.insert("g1.amplitude".to_string(), 4.0);
        assert_eq!(ast.eval(&values).unwrap(), 3.0);
    }

    #[test]
    fn references_collected() {
        let ast = parse("a.x + b.y * c.z").unwrap();
        let refs = ast.references();
        assert_eq!(refs, vec!["a.x", "b.y", "c.z"]);
    }

    #[test]
    fn parse_rejects_trailing_garbage() {
        assert!(parse("1.0 +").is_err());
        assert!(parse("g1.amplitude g2.amplitude").is_err());
        assert!(parse("g1.").is_err());
        assert!(parse("").is_err());
    }

    #[test]
    fn plan_orders_dependencies() {
        // c2 depends on c1; provide them out of order — plan must put c1 first.
        let plan = TiedPlan::build(vec![
            ("c2.amp", "2.0 * c1.amp"),
            ("c1.amp", "0.5 * g1.amplitude"),
        ])
        .unwrap();
        assert_eq!(plan.len(), 2);
        let order: Vec<&str> = plan.order.iter().map(|t| t.target.as_str()).collect();
        let pos_c1 = order.iter().position(|t| *t == "c1.amp").unwrap();
        let pos_c2 = order.iter().position(|t| *t == "c2.amp").unwrap();
        assert!(pos_c1 < pos_c2, "c1.amp must be evaluated before c2.amp");
    }

    #[test]
    fn plan_apply_resolves_chain() {
        let plan = TiedPlan::build(vec![
            ("c2.amp", "2.0 * c1.amp"),
            ("c1.amp", "0.5 * g1.amplitude"),
        ])
        .unwrap();
        let mut values = HashMap::new();
        values.insert("g1.amplitude".to_string(), 8.0);
        plan.apply(&mut values).unwrap();
        assert_eq!(values["c1.amp"], 4.0);
        assert_eq!(values["c2.amp"], 8.0);
    }

    #[test]
    fn apply_reporting_names_the_first_failure_and_leaves_no_old_value() {
        let plan = TiedPlan::build(vec![
            ("c2.amp", "2.0 * c1.amp"),
            ("c1.amp", "g1.amplitude / (g1.center - g1.center)"),
            ("c3.amp", "g1.width"),
        ])
        .unwrap();
        let mut values: HashMap<String, f64> = [
            ("g1.amplitude", 8.0),
            ("g1.center", 1.0),
            ("c1.amp", 7.0),
            ("c2.amp", 7.0),
            ("c3.amp", 7.0),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        let failure = plan.apply_reporting(&mut values).expect("a tie fails");
        assert_eq!(failure.target, "c1.amp");
        assert_eq!(failure.cause, "expr division by zero");
        assert_eq!(failure.node_and_param(), ("c1", "amp"));
        assert_eq!(
            failure.to_string(),
            "the tie of 'c1.amp' cannot be evaluated: expr division by zero"
        );
        for target in ["c1.amp", "c2.amp", "c3.amp"] {
            assert!(values[target].is_nan(), "{target} kept {}", values[target]);
        }

        let ok = TiedPlan::build(vec![("c1.amp", "0.5 * g1.amplitude")]).unwrap();
        assert_eq!(ok.apply_reporting(&mut values), None);
        assert_eq!(values["c1.amp"], 4.0);
    }

    /// The first tie without a finite value is named, its target holds NaN and
    /// not infinity, and a tie on it fails too, although `1 / inf` is finite.
    #[test]
    fn a_non_finite_tie_fails_and_takes_its_dependents_along() {
        let plan = TiedPlan::build(vec![
            ("c2.amp", "1 / c1.amp"),
            ("c1.amp", "g1.amplitude * 1e308"),
            ("c3.amp", "g1.amplitude"),
        ])
        .unwrap();
        let start: HashMap<String, f64> = [("g1.amplitude".to_string(), 8.0)].into();
        let mut values = start.clone();
        let failure = plan.apply_reporting(&mut values).expect("a tie fails");
        assert_eq!(
            failure.to_string(),
            "the tie of 'c1.amp' cannot be evaluated: its value is infinite"
        );
        assert!(values["c1.amp"].is_nan() && values["c2.amp"].is_nan());
        assert_eq!(values["c3.amp"], 8.0);
        let e = plan.apply(&mut start.clone()).expect_err("applied");
        assert_eq!(e.to_string(), "evaluation error: its value is infinite");
    }

    #[test]
    fn apply_reporting_names_a_missing_key() {
        let plan = TiedPlan::build(vec![("c1.amp", "g1.width")]).unwrap();
        let failure = plan
            .apply_reporting(&mut HashMap::new())
            .expect("a missing key fails");
        assert_eq!(
            failure.cause,
            "missing parameter key 'g1.width' in params_flat"
        );
    }

    #[test]
    fn plan_detects_cycle_a_b_a() {
        // a → b → a  (a references b, b references a)
        let res = TiedPlan::build(vec![("a.p", "b.p + 1.0"), ("b.p", "a.p * 2.0")]);
        assert!(res.is_err(), "a→b→a cycle must be rejected");
        let msg = format!("{}", res.unwrap_err());
        assert!(msg.contains("cycle"), "error should mention cycle: {msg}");
    }

    #[test]
    fn plan_detects_self_cycle() {
        let res = TiedPlan::build(vec![("a.p", "a.p + 1.0")]);
        assert!(res.is_err(), "self-reference cycle must be rejected");
    }

    #[test]
    fn plan_rejects_duplicate_target() {
        let res = TiedPlan::build(vec![("a.p", "1.0"), ("a.p", "2.0")]);
        assert!(res.is_err());
    }
}
