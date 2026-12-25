//! Types representing the dataflows in an [`Encoding`](super::Encoding).

use std::fmt::{Debug, Display};
use std::ops::{Index, IndexMut};

use log::trace;
use serde::{Deserialize, Serialize};

use crate::arch::{Arch, Register};
use crate::encoding::bitpattern::{FlowInputLocation, FlowOutputLocation, FlowValueLocation};
use crate::instr::Instruction;
use crate::semantics::{ARG_NAMES, Computation};
use crate::state::{Area, SystemState};
use crate::value::{AsValue, OwnedValue, Value};

mod accesses;
mod address_computation;
mod inputs;
mod locs;

pub use accesses::*;
pub use address_computation::*;
pub use inputs::*;
pub use locs::*;

/// A collection of dataflows and memory accesses.
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "schemars",
    schemars(bound = "A: schemars::JsonSchema, A::Reg: schemars::JsonSchema, C: schemars::JsonSchema")
)]
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(bound(serialize = "C: Serialize", deserialize = "C: Deserialize<'de>"))]
pub struct Dataflows<A: Arch, C> {
    /// The memory accesses of these dataflows.
    pub addresses: MemoryAccesses<A>,

    /// The outputs of the dataflows.
    pub outputs: Vec<Dataflow<A, C>>,

    /// Whether any dependent bytes were found during Dataflow Analysis.
    pub found_dependent_bytes: bool,
}

fn none<T>() -> Option<T> {
    None
}

/// A single dataflow.
/// Has one target (destination), and zero or more inputs (sources).
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "schemars",
    schemars(bound = "A: schemars::JsonSchema, A::Reg: schemars::JsonSchema, C: schemars::JsonSchema")
)]
#[derive(Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(bound(serialize = "C: Serialize", deserialize = "C: Deserialize<'de>"))]
pub struct Dataflow<A: Arch, C> {
    /// The storage location in which the result of the computation of this dataflow is saved.
    pub target: Dest<A>,

    /// The sources of the dataflow.
    pub inputs: Inputs<A>,

    /// The computation applied to the inputs to compute the value that is written to `target`.
    #[serde(default = "none::<C>")]
    pub computation: Option<C>,

    /// Whether this dataflow has unobservable external inputs.
    /// If true, `computation` must be `None` and `inputs` should be empty.
    #[serde(default)]
    pub unobservable_external_inputs: bool,
}

impl<A: Arch, C> Dataflow<A, C> {
    /// Returns the inputs of the dataflow.
    #[inline(always)]
    pub fn inputs(&self) -> &Inputs<A> {
        &self.inputs
    }

    /// Returns the storage locatin to which the result of the computation is written.
    #[inline(always)]
    pub fn target(&self) -> &Dest<A> {
        &self.target
    }
}

impl<A: Arch, C> Index<usize> for Dataflows<A, C> {
    type Output = Dataflow<A, C>;

    fn index(&self, index: usize) -> &Dataflow<A, C> {
        &self.outputs[index]
    }
}

impl<A: Arch, C> IndexMut<usize> for Dataflows<A, C> {
    fn index_mut(&mut self, index: usize) -> &mut Dataflow<A, C> {
        &mut self.outputs[index]
    }
}

impl<A: Arch, C> Debug for Dataflow<A, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "[{:?}] <{}= {{ ",
            self.target,
            if self.unobservable_external_inputs { "*?" } else { "" }
        )?;

        for input in self.inputs.iter() {
            write!(f, "{input:?} ")?;
        }

        write!(f, "}}")?;

        Ok(())
    }
}

impl<A: Arch, C> Dataflows<A, C> {
    /// Returns the instruction for which these dataflow apply.
    pub fn instr(&self) -> &Instruction {
        &self.addresses.instr
    }

    /// Iterates over all dataflows.
    pub fn output_dataflows(&self) -> impl Iterator<Item = &Dataflow<A, C>> {
        self.outputs.iter()
    }

    /// Returns the dataflow at position `index`.
    pub fn output_dataflow(&self, index: usize) -> &Dataflow<A, C> {
        &self.outputs[index]
    }

    fn iter_with_locations(&self) -> impl Iterator<Item = FlowGroup<'_, A>> {
        self.outputs.iter().enumerate().map(|(output_index, output)| FlowGroup {
            inputs: &output.inputs,
            target: Some(&output.target),
            location: FlowOutputLocation::Output(output_index),
        })
    }

    fn inputs(&self) -> impl Iterator<Item = (FlowInputLocation, &Source<A>)> {
        self.iter_with_locations().flat_map(|g| g.iter_with_locations())
    }

    /// Returns all sources in these dataflows.
    pub fn values(&self) -> impl Iterator<Item = (FlowValueLocation, Source<A>)> + '_ {
        self.inputs().map(|(loc, input)| (loc.into(), *input)).chain(
            self.iter_with_locations()
                .map(|g| (g.location(), g.target()))
                .filter_map(|x| match x {
                    (FlowOutputLocation::Output(output_index), Some(dest)) => {
                        Some((FlowValueLocation::Output(output_index), Source::Dest(*dest)))
                    },
                    (FlowOutputLocation::MemoryAccess(_), None) => None,
                    _ => unreachable!(),
                }),
        )
    }

    /// Returns the dataflow with `target` set to `loc`.
    pub fn get(&self, loc: &Dest<A>) -> Option<&Dataflow<A, C>> {
        self.outputs.iter().find(|flow| &flow.target == loc)
    }

    /// Returns the memory areas read or written by these dataflows.
    pub fn extract_memory_areas<'a>(&'a self, state: &'a SystemState<A>) -> impl Iterator<Item = Area> + 'a {
        self.addresses
            .iter()
            .map(|access| Area::new(access.compute_address(state), access.size.end))
    }

    /// Returns the memory areas read or written by these dataflows.
    /// Immediate value references in address computations are resolved to `part_values`,
    /// the part values extracted from the instruction.
    pub fn extract_memory_areas_with_parts<'a>(
        &'a self, state: &'a SystemState<A>, part_values: &'a [u64],
    ) -> impl Iterator<Item = Area> + 'a {
        self.addresses
            .iter()
            .map(move |access| Area::new(access.compute_address_with_parts(state, part_values), access.size.end))
    }

    /// Executes the dataflows on `state`, modifying the `state`.
    ///
    /// Panics if any dataflow references an immediate value. Dataflows obtained from
    /// [`Encoding::instantiate`](super::Encoding::instantiate) never do; for dataflows that still
    /// contain immediate references (for example from
    /// [`Encoding::instantiate_partially`](super::Encoding::instantiate_partially)),
    /// use [`Self::execute_with_parts`].
    pub fn execute(&self, state: &mut SystemState<A>)
    where
        C: Computation,
    {
        // TODO: Verify addresses are mapped correctly
        let outputs = self
            .outputs
            .iter()
            .map(|flow| {
                let inputs = flow
                    .inputs
                    .iter()
                    .map(|input| match input {
                        Source::Dest(dest) => state.get_dest(dest),
                        Source::Imm(_) => panic!("No imms should be here"),
                        Source::Const {
                            value, ..
                        } => Value::Num(*value),
                    })
                    .collect::<Vec<_>>();
                let output = flow.computation.as_ref().unwrap().evaluate(&inputs);
                trace!(
                    "{:X?} with {} -> {:X?}",
                    inputs,
                    flow.computation.as_ref().unwrap().display(ARG_NAMES),
                    output
                );
                (flow.target, output)
            })
            .collect::<Vec<_>>();

        for (target, value) in outputs {
            state.set_dest(
                &target,
                &match &value {
                    OwnedValue::Num(n) => Value::Num(*n),
                    OwnedValue::Bytes(b) => Value::Bytes(b),
                },
            );
        }
    }

    /// Executes the dataflows on `state`, modifying the `state`, resolving immediate value
    /// references to `part_values` (the part values extracted from the instruction, see
    /// `Encoding::extract_parts`).
    ///
    /// This differs from [`Self::execute`] in two ways that matter when the dataflows are
    /// evaluated against a state that was not constructed from these exact memory accesses:
    ///
    /// - Memory outputs are written by *address*: the address of each memory access is
    ///   computed from `state` and `part_values`, and the bytes are stored into every
    ///   memory entry of `state` that contains that address. [`Self::execute`] instead
    ///   writes memory output `n` into memory entry `n`, which requires the memory layout
    ///   of `state` to match the access list one-to-one.
    /// - Register outputs whose computed value equals the register's value before
    ///   execution are skipped. When two outputs alias the same register (e.g.
    ///   `xadd eax, eax` has one output writing `eax + eax` and another writing the
    ///   original `eax`), the declaration order of the outputs would otherwise decide
    ///   which write wins; skipping the identity write preserves the non-identity
    ///   sibling's result. For non-aliased outputs this is a no-op.
    ///
    /// Panics if any output has no computation, or if an immediate reference has no
    /// corresponding entry in `part_values`.
    pub fn execute_with_parts(&self, state: &mut SystemState<A>, part_values: &[u64])
    where
        C: Computation,
    {
        self.execute_with_parts_in_order(state, part_values, 0..self.outputs.len())
    }

    /// Like [`Self::execute_with_parts`], but writes the outputs in the order given by
    /// `order` (indices into [`Self::outputs`]) instead of in declaration order.
    ///
    /// Every output is still computed from the state as it was before execution; only
    /// the order of the writes changes. That order matters when two outputs can be the
    /// same location and neither is an identity write, e.g. `mulx r, r, m` with one
    /// register as both destinations: the write that lands last decides the result.
    /// [`Encoding::execute_with_parts`](super::Encoding::execute_with_parts) derives
    /// `order` from the encoding's recorded write orderings.
    ///
    /// Indices that are out of range are ignored, and an output is written at most once,
    /// at its first position in `order`. Outputs that `order` does not name are not written.
    pub fn execute_with_parts_in_order(
        &self, state: &mut SystemState<A>, part_values: &[u64], order: impl IntoIterator<Item = usize>,
    ) where
        C: Computation,
    {
        let memory_addresses = self
            .addresses
            .iter()
            .map(|access| access.compute_address_with_parts(state, part_values).as_u64())
            .collect::<Vec<_>>();

        let outputs = self
            .outputs
            .iter()
            .map(|flow| {
                let inputs = flow
                    .inputs
                    .iter()
                    .map(|input| match input {
                        Source::Dest(dest) => state.get_dest(dest),
                        Source::Imm(n) => match part_values.get(*n) {
                            Some(value) => Value::Num(*value),
                            None => panic!(
                                "No value provided for immediate {n} ({} part values given)",
                                part_values.len()
                            ),
                        },
                        Source::Const {
                            value, ..
                        } => Value::Num(*value),
                    })
                    .collect::<Vec<_>>();
                let computation = flow
                    .computation
                    .as_ref()
                    .unwrap_or_else(|| panic!("Output {:?} has no computation", flow.target));
                let output = computation.evaluate(&inputs);
                trace!("{:X?} with {} -> {:X?}", inputs, computation.display(ARG_NAMES), output);

                let original = state.get_dest(&flow.target).to_owned_value();
                (flow.target, output, original)
            })
            .collect::<Vec<_>>();

        let mut outputs = outputs.into_iter().map(Some).collect::<Vec<_>>();
        for index in order {
            let Some((target, value, original)) = outputs.get_mut(index).and_then(Option::take) else {
                continue;
            };
            match target {
                Dest::Reg(..) if value == original => (),
                Dest::Mem(index, size) => {
                    let addr = memory_addresses[index];
                    let num_bytes = size.num_bytes();
                    let bytes = match &value {
                        OwnedValue::Num(n) => (0..num_bytes).map(|j| (n >> (j * 8)) as u8).collect::<Vec<_>>(),
                        OwnedValue::Bytes(b) => b[..num_bytes.min(b.len())].to_vec(),
                    };

                    let mut written = false;
                    for entry in 0..state.memory().len() {
                        let (base, _, data) = state.memory().get(entry);
                        let base = base.as_u64();
                        if addr >= base && addr < base + data.len() as u64 {
                            let offset = (addr - base) as usize + size.start_byte;
                            state.memory_mut().get_mut(entry).modify_data(|data| {
                                for (j, &byte) in bytes.iter().enumerate() {
                                    if let Some(slot) = data.get_mut(offset + j) {
                                        *slot = byte;
                                    }
                                }
                            });
                            written = true;
                        }
                    }

                    if !written {
                        log::warn!("Memory output {target:?} writes to address {addr:X}, which is not mapped in the state");
                    }
                },
                _ => state.set_dest(
                    &target,
                    &match &value {
                        OwnedValue::Num(n) => Value::Num(*n),
                        OwnedValue::Bytes(b) => Value::Bytes(b),
                    },
                ),
            }
        }
    }

    /// Maps all computations in the dataflows to new values.
    pub fn map_computations<CNew>(&self, f: impl Fn(&Inputs<A>, &C) -> Option<CNew>) -> Dataflows<A, CNew> {
        let outputs = self
            .outputs
            .iter()
            .map(|flow| Dataflow {
                target: flow.target,
                inputs: flow.inputs.clone(),
                unobservable_external_inputs: flow.unobservable_external_inputs,
                computation: flow.computation.as_ref().and_then(|c| f(&flow.inputs, c)),
            })
            .collect();

        Dataflows {
            addresses: self.addresses.clone(),
            outputs,
            found_dependent_bytes: self.found_dependent_bytes,
        }
    }

    /// Splits flag outputs in the dataflow with position `index` into individual bytes.
    pub fn split_flag_output(&mut self, index: usize) -> usize {
        let output = self.outputs.remove(index);
        let mut num = 0;
        match output.target {
            Dest::Reg(r, size) if r.is_flags() => {
                for byte in size.start_byte..=size.end_byte {
                    let mut inputs = output.inputs.clone();
                    let s = Source::Dest(Dest::Reg(r, Size::new(byte, byte)));
                    if !inputs.contains(&s) {
                        inputs.push(s);
                    }

                    num += 1;
                    self.outputs.push(Dataflow {
                        target: Dest::Reg(r, Size::new(byte, byte)),
                        inputs,
                        unobservable_external_inputs: output.unobservable_external_inputs,
                        computation: None,
                    });
                }
            },
            _ => unimplemented!(),
        }

        num
    }

    /// Maps each source and destination in the dataflows and memory accesses to new values.
    pub fn map(
        &self, instr: Instruction, map_flows: impl Fn(FlowValueLocation, &Source<A>) -> Option<Source<A>>,
        map_address_computations: impl Fn(usize, &AddressComputation) -> Option<AddressComputation>,
    ) -> Dataflows<A, C>
    where
        C: Clone,
    {
        let addresses = self.addresses.map(instr, &map_flows, map_address_computations);
        let outputs = self
            .outputs
            .iter()
            .enumerate()
            .map(|(output_index, flow)| Dataflow {
                target: map_flows(FlowValueLocation::Output(output_index), &Source::Dest(flow.target))
                    .unwrap()
                    .unwrap_dest(),
                inputs: Inputs::unsorted(
                    flow.inputs
                        .iter()
                        .enumerate()
                        .flat_map(|(input_index, input)| {
                            map_flows(
                                FlowValueLocation::InputForOutput {
                                    output_index,
                                    input_index,
                                },
                                input,
                            )
                        })
                        .collect::<Vec<_>>(),
                ),
                unobservable_external_inputs: flow.unobservable_external_inputs,
                computation: flow.computation.clone(),
            })
            .collect::<Vec<_>>();

        Dataflows {
            addresses,
            outputs,
            found_dependent_bytes: self.found_dependent_bytes,
        }
    }

    /// Adds an immediate value to all outputs in `output_indices`.
    /// Returns a list containing the locations of the inserted [`Source::Imm`]s.
    pub fn insert_imm_value(&mut self, output_indices: impl Iterator<Item = usize>, part_index: usize) -> Vec<FlowInputLocation> {
        let mut result = Vec::new();
        for index in output_indices {
            let values = &mut self.outputs[index].inputs;

            result.push(FlowInputLocation::InputForOutput {
                output_index: index,
                input_index: values.len(),
            });
            values.push(Source::Imm(part_index));
        }

        result
    }

    /// Adds an immediate value to all memory accesses and outputs in `locations`.
    /// Returns a list containing the locations of the inserted [`Source::Imm`]s.
    pub fn insert_memory_imms(
        &mut self, locations: &[FlowOutputLocation], offset: i64, part_index: usize,
    ) -> Vec<FlowInputLocation>
    where
        C: Debug,
    {
        let mut result = Vec::new();

        for &location in locations.iter() {
            match location {
                FlowOutputLocation::Output(index) => {
                    let inputs = &mut self.outputs[index].inputs;
                    result.push(location.input(inputs.len()));
                    inputs.push(Source::Imm(part_index));
                },
                FlowOutputLocation::MemoryAccess(index) => {
                    let access = &mut self.addresses[index];
                    assert!(
                        access.inputs.iter().all(|input| !matches!(input, Source::Imm(_))),
                        "Memory access {index} already contains an immediate value: {self:?}"
                    );

                    result.push(FlowInputLocation::MemoryAddress {
                        memory_index: index,
                        input_index: access.inputs.len(),
                    });

                    access.inputs.push(Source::Imm(part_index));
                    access.calculation.offset = access.calculation.offset.wrapping_sub(offset);
                    access.calculation.add_constant_term();
                },
            }
        }

        result
    }

    /// Returns a list of dataflows that overlap with the list provided in `output_dataflows`.
    pub fn overlapping_outputs<'a>(
        &'a self, output_dataflows: &'a [&'a Dataflow<A, C>],
    ) -> impl Iterator<Item = &'a Dataflow<A, C>> {
        self.output_dataflows().filter(|other_output| {
            output_dataflows
                .iter()
                .any(|output_dataflow| other_output.target.overlaps(&output_dataflow.target))
        })
    }
}

#[derive(Debug)]
struct FlowGroup<'a, A: Arch> {
    inputs: &'a Inputs<A>,
    target: Option<&'a Dest<A>>,
    location: FlowOutputLocation,
}

impl<'a, A: Arch> FlowGroup<'a, A> {
    pub fn location(&self) -> FlowOutputLocation {
        self.location
    }

    pub fn iter_with_locations(&self) -> impl Iterator<Item = (FlowInputLocation, &'a Source<A>)> + use<'a, A> {
        let location = self.location;
        self.inputs
            .iter()
            .enumerate()
            .map(move |(index, el)| (location.input(index), el))
    }

    pub fn target(&self) -> Option<&'a Dest<A>> {
        self.target
    }
}

impl<A: Arch, C: Computation> Display for Dataflows<A, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "{:?} {:02X?}", self.instr(), self.instr().bytes())?;

        for (index, access) in self.addresses.iter().enumerate() {
            write!(
                f,
                "{:10} = ",
                format!(
                    "Addr{}(m{})",
                    match access.kind {
                        AccessKind::Executable => "X ",
                        AccessKind::Input => "R ",
                        AccessKind::InputOutput => "RW",
                    },
                    index
                )
            )?;

            let names = access.inputs.iter().map(|input| format!("{}", input)).collect::<Vec<_>>();

            writeln!(f, "{}", access.calculation.display(&names))?;
        }

        for output in self.output_dataflows() {
            match &output.computation {
                Some(computation) => {
                    let names = output.inputs.iter().map(|input| input.to_string()).collect::<Vec<_>>();

                    writeln!(
                        f,
                        "{:10} := {}",
                        format!("{}", output.target.clone()),
                        computation.display(&names)
                    )?;
                },
                None => {
                    writeln!(f, "{:10} := {}", format!("{}", output.target.clone()), output.inputs)?;
                },
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::arch::CpuState;
    use crate::arch::fake::FakeReg::*;
    use crate::arch::fake::{FakeArch, FakeReg, FakeState};
    use crate::encoding::dataflows::{
        AccessKind, AddressComputation, Dataflow, Dataflows, Dest, Inputs, MemoryAccess, MemoryAccesses, Size, Source,
    };
    use crate::instr::Instruction;
    use crate::state::{Addr, MemoryState, Permissions, SystemState};
    use crate::value::{MutValue, Value};

    fn set_reg(state: &mut SystemState<FakeArch>, reg: FakeReg, value: u64) {
        state.cpu_mut().modify_reg(reg, |v| match v {
            MutValue::Num(n) => *n = value,
            MutValue::Bytes(_) => unreachable!(),
        });
    }

    /// `R0 := R1 + imm0; mem[imm0] := R1`, where `imm0` is the first immediate part of the instruction.
    fn dataflows_with_immediate() -> Dataflows<FakeArch, AddressComputation> {
        Dataflows {
            addresses: MemoryAccesses {
                instr: Instruction::new(&[0x00]),
                memory: vec![MemoryAccess {
                    kind: AccessKind::InputOutput,
                    inputs: Inputs::sorted(vec![Source::Imm(0)]),
                    size: 1..1,
                    calculation: AddressComputation::unscaled_sum(1),
                    alignment: 1,
                }],
                use_trap_flag: false,
            },
            outputs: vec![
                Dataflow {
                    target: Dest::Reg(R0, Size::qword()),
                    inputs: Inputs::sorted(vec![Dest::Reg(R1, Size::qword()).into(), Source::Imm(0)]),
                    computation: Some(AddressComputation::unscaled_sum(2)),
                    unobservable_external_inputs: false,
                },
                Dataflow {
                    target: Dest::Mem(0, Size::new(0, 0)),
                    inputs: Inputs::sorted(vec![Dest::Reg(R1, Size::qword()).into()]),
                    computation: Some(AddressComputation::unscaled_sum(1)),
                    unobservable_external_inputs: false,
                },
            ],
            found_dependent_bytes: false,
        }
    }

    fn state_with_r1(r1: u64, memory: MemoryState) -> SystemState<FakeArch> {
        let mut state = SystemState::new(FakeState::default(), memory);
        set_reg(&mut state, R1, r1);
        state
    }

    #[test]
    fn execute_with_parts_resolves_immediates() {
        let dataflows = dataflows_with_immediate();
        // Two entries cover the written address; both must observe the write.
        let mut state = state_with_r1(
            5,
            MemoryState::new(
                [
                    (Addr::new(0x1000), Permissions::ReadWrite, vec![0; 8]),
                    (Addr::new(0x0ffc), Permissions::ReadWrite, vec![0; 8]),
                    (Addr::new(0x2000), Permissions::ReadWrite, vec![0; 8]),
                ]
                .into_iter(),
            ),
        );

        assert_eq!(
            dataflows
                .extract_memory_areas_with_parts(&state, &[0x1000])
                .next()
                .unwrap()
                .start_addr(),
            Addr::new(0x1000)
        );

        dataflows.execute_with_parts(&mut state, &[0x1000]);

        assert_eq!(state.get_dest(&Dest::Reg(R0, Size::qword())), Value::Num(0x1005));
        assert_eq!(state.memory().get(0).2, vec![5, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(state.memory().get(1).2, vec![0, 0, 0, 0, 5, 0, 0, 0]);
        assert_eq!(state.memory().get(2).2, vec![0; 8]);
    }

    #[test]
    #[should_panic(expected = "no value provided for immediate 0")]
    fn execute_with_parts_requires_all_immediates() {
        let dataflows = dataflows_with_immediate();
        let mut state = state_with_r1(5, MemoryState::new(std::iter::empty()));
        dataflows.execute_with_parts(&mut state, &[]);
    }

    #[test]
    fn execute_with_parts_in_order_decides_which_aliased_write_wins() {
        // Two outputs target R0 and neither is an identity write: `R0 := R1 + R2` and
        // `R0 := R1` (the shape of `mulx r, r, m` with one register as both destinations).
        let dataflows = Dataflows::<FakeArch, AddressComputation> {
            addresses: MemoryAccesses {
                instr: Instruction::new(&[0x00]),
                memory: Vec::new(),
                use_trap_flag: false,
            },
            outputs: vec![
                Dataflow {
                    target: Dest::Reg(R0, Size::qword()),
                    inputs: Inputs::sorted(vec![Dest::Reg(R1, Size::qword()).into(), Dest::Reg(R2, Size::qword()).into()]),
                    computation: Some(AddressComputation::unscaled_sum(2)),
                    unobservable_external_inputs: false,
                },
                Dataflow {
                    target: Dest::Reg(R0, Size::qword()),
                    inputs: Inputs::sorted(vec![Dest::Reg(R1, Size::qword()).into()]),
                    computation: Some(AddressComputation::unscaled_sum(1)),
                    unobservable_external_inputs: false,
                },
            ],
            found_dependent_bytes: false,
        };
        let run = |order: &[usize]| {
            let mut state = state_with_r1(3, MemoryState::new(std::iter::empty()));
            set_reg(&mut state, R0, 100);
            set_reg(&mut state, R2, 4);
            dataflows.execute_with_parts_in_order(&mut state, &[], order.iter().copied());
            match state.get_dest(&Dest::Reg(R0, Size::qword())) {
                Value::Num(n) => n,
                Value::Bytes(_) => unreachable!(),
            }
        };

        // The last write wins, and both are computed from the initial state.
        assert_eq!(run(&[0, 1]), 3);
        assert_eq!(run(&[1, 0]), 7);
        // Out-of-range and repeated indices are ignored; unnamed outputs are not written.
        assert_eq!(run(&[1, 9, 0, 1]), 7);
        assert_eq!(run(&[0]), 7);
        assert_eq!(run(&[]), 100);

        // Declaration order is what `execute_with_parts` uses.
        let mut state = state_with_r1(3, MemoryState::new(std::iter::empty()));
        set_reg(&mut state, R2, 4);
        dataflows.execute_with_parts(&mut state, &[]);
        assert_eq!(state.get_dest(&Dest::Reg(R0, Size::qword())), Value::Num(3));
    }

    #[test]
    fn execute_with_parts_skips_identity_writes_to_aliased_registers() {
        // Two outputs target R0: `R0 := R0 + R1` and `R0 := R0` (the model of e.g. `xadd eax, eax`).
        // The result must not depend on the declaration order of the outputs.
        let make = |identity_first: bool| {
            let sum = Dataflow {
                target: Dest::Reg(R0, Size::qword()),
                inputs: Inputs::sorted(vec![Dest::Reg(R0, Size::qword()).into(), Dest::Reg(R1, Size::qword()).into()]),
                computation: Some(AddressComputation::unscaled_sum(2)),
                unobservable_external_inputs: false,
            };
            let identity = Dataflow {
                target: Dest::Reg(R0, Size::qword()),
                inputs: Inputs::sorted(vec![Dest::Reg(R0, Size::qword()).into()]),
                computation: Some(AddressComputation::unscaled_sum(1)),
                unobservable_external_inputs: false,
            };
            Dataflows::<FakeArch, AddressComputation> {
                addresses: MemoryAccesses {
                    instr: Instruction::new(&[0x00]),
                    memory: Vec::new(),
                    use_trap_flag: false,
                },
                outputs: if identity_first {
                    vec![identity, sum]
                } else {
                    vec![sum, identity]
                },
                found_dependent_bytes: false,
            }
        };

        for identity_first in [false, true] {
            let mut state = state_with_r1(3, MemoryState::new(std::iter::empty()));
            set_reg(&mut state, R0, 10);
            make(identity_first).execute_with_parts(&mut state, &[]);
            assert_eq!(
                state.get_dest(&Dest::Reg(R0, Size::qword())),
                Value::Num(13),
                "identity_first={identity_first}"
            );
        }
    }
}
