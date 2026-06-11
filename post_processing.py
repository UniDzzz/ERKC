"""Post-process ReaxFF bond-order trajectories for the Mo/O/S kinetic workflow.

This script converts ReaxFF bond-order output into timestep-resolved
reaction-event records for the Mo/O/S system used in this project. The
built-in element tables include molybdenum, oxygen, and sulfur valence and
coordination limits, and the SMILES export path avoids InChI-based bond-order
perception because it can add artificial hydrogens or formal charges to
transition-metal-containing species.

To apply the workflow to another chemistry, provide the ReaxFF atom-type to
atomic-number mapping with repeated -i options and update the Val and Cor
tables for any elements whose valence or coordination limits are not already
listed. Revisit the bond-order cutoff and recrossing window for the new force
field, sampling interval, and expected bond lifetimes before generating
reaction statistics.

"""

from __future__ import print_function
import sys
from openbabel import openbabel
import log as Log

# Python 2/3 compatibility
try:
    xrange
except NameError:
    xrange = range

class Node:
	def __init__(self, Id, Type, Val, Cor, Q, Bonds, Mol):
		self.id = Id
		self.type = Type
		self.val = Val
		self.cor = Cor
		self.q = Q
		self.bonds = Bonds
		self.mol = Mol

		self.atom = openbabel.OBAtom()
		self.atom.SetId(Id)
		self.atom.SetAtomicNum(Type)

class Processing:
	def __init__(self, Processing=None, Reader=None, Identify={}, Start=0, Storage=0, Static=0):
		openbabel.obErrorLog.SetOutputLevel(0)
		self.conv = openbabel.OBConversion()
		if Processing is None:
			self.log = Log.Log(Width=70)
			# Default Mo/O/S valence and coordination limits; extend these tables
			# before applying the script to elements not listed here.
			self.Val = {1: 1, 2: 0, 6: 4, 7: 5, 8: 2, 9: 1, 10: 0, 16: 6, 17: 1, 18: 0, 42: 6}
			self.Cor = {1: 1, 2: 0, 6: 4, 7: 3, 8: 2, 9: 1, 10: 0, 16: 6, 17: 1, 18: 0, 42: 6}
			self.num = Identify
			self.val = {}; self.cor = {}
			try:
				for element in Identify:
					self.val[element] = self.Val[Identify[element]]
					self.cor[element] = self.Cor[Identify[element]]
			except: self.log.printIssue(Text='some elements are not supported by the internal valence list. Please extend the list of supported elements by adding to Processing.Val', Fatal=True)
			self.start = Start
			self.static = Static
			self.storage = Storage


			self.timestep = 0
			self.dt_min = self.extractTimeResolution(Reader)

			self.bond = [[], []]
			self.update = [[], []]
			self.reaction = {}
			self.active = {}
			self.switch = False
		else:
			self.log = Processing.log
			self.Val = Processing.Val
			self.num = Processing.num
			self.val = Processing.val
			self.start = Start
			self.static = Processing.static
			self.storage = Processing.storage

			openbabel.obErrorLog.SetOutputLevel(0)
			self.conv = openbabel.OBConversion()

			self.timestep = 0
			self.dt_min = Processing.dt_min
			self.atom = Processing.atom
			self.molecule = Processing.molecule

			self.bond = Processing.bond
			self.update = Processing.update
			self.reaction = Processing.reaction
			self.active = Processing.active
			self.switch = Processing.switch

		self.steps = self.bondGenerator(Reader=Reader, Read=self.storage)
		self.step = next(self.steps); self.step = next(self.steps)
		fail = False
		while int(self.step[0]) < Start and not fail:
			try: self.step = self.steps.next()
			except: fail = True
		if fail: self.log.printIssue(Text='start time exceeds largest timestep. Nothing will be read from this bond order file.', Fatal=False)

		# . use generated first step to init atoms, bonds, molecules and virtual reactions
		if Processing is None:
			self.reaction, self.atom, self.molecule, self.bond[not self.switch] = self.initSystem()

	def processStep(self, Recrossing=True, Steps=1, Skip=1, Close=True):
		self.timestep, self.bond[self.switch] = self.extractBonds(Step=self.step, Bond=self.bond[self.switch], Static=self.static)
		self.bond[self.switch], tsbond = self.splitBonds(Bond=self.bond[self.switch], Atom=self.atom)
		self.update = self.reduceBonds(Old=self.bond[not self.switch], New=self.bond[self.switch])
		if self.update[0] or self.update[1]:
			atom = dict(self.atom)
			molecule = self.molecule
			self.molecule, self.atom = self.updateSystem(molecule, atom, self.update)
			for mol in self.molecule:
				if mol[1] == 'changed': mol[1] = self.canonical(mol[0], self.atom)
			self.reaction[self.timestep] = self.chkReactions([molecule, atom], [self.molecule, self.atom], self.update)
			# . active atoms
			self.active[self.timestep] = []
			for b in self.update[0]:
				self.active[self.timestep].append(b[1][0])
				self.active[self.timestep].append(b[1][1])
			for b in self.update[1]:
				self.active[self.timestep].append(b[1][0])
				self.active[self.timestep].append(b[1][1])
			# . recrossing
			if not Recrossing: self.reaction = self.filterRecrossing(Reaction=self.reaction, Timestep=self.timestep, Filter=Steps*self.dt_min, Debug=False)
			self.switch = not self.switch
		try:
			for i in xrange(Skip): self.step = next(self.steps)
			tmpReaction = {}
			if not Recrossing:
				for t in self.reaction:
					if self.timestep-t >= Steps*self.dt_min:
						tmpReaction[t] = self.reaction[t]
				for t in tmpReaction:
					self.reaction.pop(t,None)
			else: tmpReaction[self.timestep] = self.reaction.pop(self.timestep, [])
			return self.timestep, tmpReaction
		except:
			if Close: self.closeSystem()
			return -self.timestep, self.reaction


	def extractTimeResolution(self, Reader):
		line = Reader.readline()
		if 'Timestep' not in line:
			self.log.printIssue(Text='missing keyword "Timestep" at beginning of file '+Reader.name+'. The time resolution could not be retrieved.', Fatal=True)
		words = line.split()
		time0 = int(words[2])

		for i in range(7):
			line = Reader.readline()
		while line[0] != '#':
			line = Reader.readline()
		line = Reader.readline()
		if 'Timestep' not in line:
			self.log.printIssue(Text='missing keyword "Timestep" at second time step of file '+Reader.name+'. The time resolution could not be retrieved.', Fatal=True)
		words = line.split()
		time1 = int(words[2])
		dt = time1 - time0

		# . rewind file to beginning
		Reader.seek(0,0)

		return dt

	def initSystem(self):
		reaction = {}
		atoms = {}
		molecules = []
		bonds = []
		# . set bonds, atoms.ID .Type .Val
		for line in self.step[7:-2]:
			words = line.split()
			ID, TYPE, NB = int(words[0]), int(words[1]), int(words[2])
			BP = [int(words[i]) for i in xrange(3,3+NB)]
			BO = [float(words[i]) for i in xrange(4+NB,4+2*NB)]
			for i in xrange(NB):
				if BO[i] > self.static and ID < BP[i]:
					bonds.append([BO[i], [ID, BP[i]]])
			Q = float(words[6+2*NB])
			molecules.append([[],''])
			try: atoms[ID] = Node(
				Id = ID,
				Type = self.num[TYPE],
				Val = self.val[TYPE],
				Cor = self.cor[TYPE],
				Q = Q,
				Bonds = {},
				Mol = -1)
			except: self.log.printIssue(Text='missing identify for '+words[1]+'. The code does not know how to treat this/these atoms. Please restart the program and supply all required identifiers as follows:\n\n-i <element ID in ReaxFF>:<atomic number of element>', Fatal=True)
		bonds.sort(reverse=True)

		# . strip bonds from transitionals and set atom.Bonds
		bonds, tsbonds = self.splitBonds(bonds, atoms)
		for bond in bonds:
			if bond[1]:
				atoms[bond[1][0]].bonds[bond[1][1]] = bond[0]
				atoms[bond[1][1]].bonds[bond[1][0]] = bond[0]

		# . define recursive method that visits all atoms via bond partners
		def setMolIDRecursive(ID, Mol):
			if atoms[ID].mol < 0:
				atoms[ID].mol = Mol
				molecules[Mol][0].append(ID)
				for partner in atoms[ID].bonds:
					setMolIDRecursive(partner, Mol)
			return

		# . set molecule IDs in atoms.Mol and fill molecule list
		for id in atoms:
			setMolIDRecursive(id,id-1)
		
		# . sort atom ID list in molecules
		for i in xrange(len(molecules)):
			molecules[i][0].sort()

		# . set smiles
		for mol in molecules:
			if mol[0]:
				mol[1] = self.canonical(mol[0],atoms)

		# . set initial (virtual) reactions
		reaction[int(self.step[0])] = [ [[],[mol]] for mol in molecules if mol[0] ]

		return reaction, atoms, molecules, bonds

	def closeSystem(self):
		if self.timestep not in self.reaction:
			self.reaction[self.timestep] = []
		self.reaction[self.timestep] += [ [[mol],[]] for mol in self.molecule if mol[0] ]
		return None

	def bondGenerator(self, Reader, Read=10000):
		data = b''
		done = False
		while not done:
			while data.count(b'Timestep') < 2 and not done:
				try:
					chunk = Reader.read(Read)
					if not chunk:
						done = True
					else:
						if isinstance(chunk, str):
							chunk = chunk.encode('utf-8')
						data += chunk
				except: done = True
			if isinstance(data, bytes):
				data_str = data.decode('utf-8', errors='ignore')
			else:
				data_str = data
			steps = data_str.split('# Timestep ')
			if not done:
				data = steps[-1].encode('utf-8') if isinstance(steps[-1], str) else steps[-1]
				del steps[-1]
			for step in steps: yield step.split('\n')

	def dumpGenerator(self, Reader, Read=10000):
		data = b''
		done = False
		while not done:
			while data.count(b'ITEM: TIMESTEP') < 2 and not done:
				try:
					chunk = Reader.read(Read)
					if not chunk:
						done = True
					else:
						if isinstance(chunk, str):
							chunk = chunk.encode('utf-8')
						data += chunk
				except: done = True
			if isinstance(data, bytes):
				data_str = data.decode('utf-8', errors='ignore')
			else:
				data_str = data
			steps = data_str.split('ITEM: TIMESTEP\n')
			if not done:
				data = steps[-1].encode('utf-8') if isinstance(steps[-1], str) else steps[-1]
				del steps[-1]
			for step in steps: yield step.split('\n')

	def extractBonds(self, Step, Bond=[], Static=0.5):
		time = int(Step[0])
		lines = Step[7:-2]

		idx = 0
		LB = len(Bond)
		for i in xrange(LB): Bond[i] = [0, []]

		for line in lines:
			words = line.split()
			ID, TYPE, NB = int(words[0]), int(words[1]), int(words[2])
			BP = [int(words[i]) for i in xrange(3,3+NB)]
			BO = [float(words[i]) for i in xrange(4+NB,4+2*NB)]
			step = [[BO[i], [ID, BP[i]]] for i in xrange(NB) if BO[i] > Static]
			for bond in step:
				if ID < bond[1][1]:
					if idx < LB: Bond[idx] = bond
					else: Bond.append(bond)
					idx += 1
			Q = float(words[6+2*NB])
			self.atom[ID].q = Q
		Bond.sort(reverse=True)
		return time, Bond

	def splitBonds(self, Bond, Atom):
		tsBond = []
		if Bond:
			buff = list(zip(*Bond))
			valence = {}; coordination = {}
			for i in Atom: valence[i] = 0; coordination[i] = 0
			for i in xrange(len(buff[1])):
				b = buff[1][i]
				if not b: continue
				if Atom[b[0]].val > valence[b[0]] and Atom[b[1]].val > valence[b[1]] and Atom[b[0]].cor > coordination[b[0]] and Atom[b[1]].cor > coordination[b[1]]:
					# . Version 2017/03/29: replaced with below line
					#if buff[0][i] < 0.5: BO = 1
					#else: BO = int(round(buff[0][i]))
					BO = round(2.0*buff[0][i])/2.0
					valence[b[0]] += BO; coordination[b[0]] += 1
					valence[b[1]] += BO; coordination[b[1]] += 1
				else: Bond[i] = [0, []]
			tsBond = [[buff[0][i], buff[1][i]] for i in xrange(len(buff[0])) if Bond[i][0] == 0]
			Bond.sort(reverse=True)
		return Bond, tsBond

	def reduceBonds(self, Old, New):
		old = []; new = []
		if Old: old = list(zip(*Old))[1]
		if New: new = list(zip(*New))[1]
		depletion = [i for i in Old if i[1] and i[1] not in new and i[1][::-1] not in new]
		creation = [i for i in New if i[1] and i[1] not in old and i[1][::-1] not in old]
		return depletion, creation

	def increaseMultiplicity(self, Atom):
		Atom.SetSpinMultiplicity(Atom.GetSpinMultiplicity() + 1)
		if Atom.GetSpinMultiplicity() == 1:
			Atom.SetSpinMultiplicity(2)
		return Atom

	def decreaseMultiplicity(self, Atom):
		Atom.SetSpinMultiplicity(Atom.GetSpinMultiplicity() - 1)
		if Atom.GetSpinMultiplicity() == 1:
			Atom.SetSpinMultiplicity(0)
		return Atom

	def perceiveBondOrders(self, Molecule, Atom):
		# . generate OBMol
		frag = openbabel.OBMol()
		atoms = [None] + Molecule
		for i in Molecule:
			frag.AddAtom(Atom[i].atom)
			[frag.AddBond(atoms.index(Atom[i].id), atoms.index(bond), 1) for bond in Atom[i].bonds if Atom[i].id in atoms and bond in atoms]
		frag.AssignSpinMultiplicity(True)
		# . find potential multi-bonds
		multi = [[], []]
		for atom in openbabel.OBMolAtomIter(frag):
			if atom.GetSpinMultiplicity() > 0:
				for bond in openbabel.OBAtomBondIter(atom):
					ptr = bond.GetNbrAtom(atom)
					if ptr.GetSpinMultiplicity() > 0:
						aidx = atom.GetIdx();pidx = ptr.GetIdx()
						bo= Atom[atoms[aidx]].bonds[atoms[pidx]]
						if (pidx, aidx) in multi[1]: continue
						multi[0].append(bo-1.0)
						multi[1].append((aidx, pidx))
		# . sort in order of decreasing bond orders
		multi = sorted(zip(multi[0], multi[1]), reverse=True)
		# . loop over bonds in <multi> and set multi-bonds
		while multi:
			bond = list(multi[0]); del multi[0]
			atom = frag.GetAtom(bond[1][0])
			btom = frag.GetAtom(bond[1][1])
			if atom.GetSpinMultiplicity() > 0 and btom.GetSpinMultiplicity() > 0:
				tmp = frag.GetBond(atom, btom)
				tmp.SetBondOrder(tmp.GetBondOrder() +1)
				atom = self.decreaseMultiplicity(Atom=atom)
				btom = self.decreaseMultiplicity(Atom=btom)
				bond[0] -= 1.0
				if bond[0] > 0: multi.append(tuple(bond))
			multi = sorted(multi, reverse=True)
		# . return SMILES
		self.conv.SetInAndOutFormats('mdl', 'can')
		return self.conv.WriteString(frag).strip().replace('@@','@')

	def canonical(self, Molecule, Atom):
		# . generate OBMol
		frag = openbabel.OBMol()
		atoms = [None] + Molecule
		for i in Molecule:
			frag.AddAtom(Atom[i].atom)
			[frag.AddBond(atoms.index(Atom[i].id), atoms.index(bond), 1) for bond in Atom[i].bonds if Atom[i].id in atoms and bond in atoms]
		frag.AssignSpinMultiplicity(True)
		# . generate output
		if frag.NumHvyAtoms() > 0:
			# Avoid InChI-based bond-order perception for Mo/O/S species; it can
			# introduce artificial hydrogens or formal charges for transition metals.
			self.conv.SetInAndOutFormats('mdl','can')
			out = self.conv.WriteString(frag).strip().replace('@@','@')
		elif frag.NumAtoms() == 1: out = '[H]'
		elif frag.NumAtoms() == 2: out = '[H][H]'
		return out

	def updateSystem(self, Molecule, Atom, Bond):
		molecule = [[mol[0][:],mol[1]] for mol in Molecule]
		atom = {}
		for i in Atom:
			atom[i] = Node(Atom[i].id, Atom[i].type, Atom[i].val, Atom[i].cor, Atom[i].q, dict(Atom[i].bonds), Atom[i].mol)
		mols = len(molecule)

		# . remove bonds and split molecules
		for bond in Bond[0]:
			del atom[bond[1][0]].bonds[bond[1][1]]
			del atom[bond[1][1]].bonds[bond[1][0]]
			frag = []; new = [atom[bond[1][1]]]
			for next in new:
				if next.id not in frag:
					frag.append(next.id)
					[new.append(atom[b]) for b in next.bonds]
			frag.sort()
			# . dissociation
			if frag != molecule[atom[bond[1][0]].mol][0]:
				[molecule[atom[bond[1][0]].mol][0].remove(i) for i in frag]
				if frag: molecule[atom[bond[1][0]].mol][1] = 'changed'
				for i in xrange(mols):
					if not molecule[i][0]:
						molecule[i][0] = frag
						molecule[i][1] = 'changed'
						for j in molecule[i][0]: atom[j].mol = i
						break
			# . isomerization
			else: molecule[atom[bond[1][0]].mol][1] = 'changed'

		# . add bonds and merge molecules
		for bond in Bond[1]:
			atom[bond[1][0]].bonds[bond[1][1]] = bond[0]
			atom[bond[1][1]].bonds[bond[1][0]] = bond[0]
			# . association
			if bond[1][1] not in molecule[atom[bond[1][0]].mol][0]:
				molecule[atom[bond[1][0]].mol][0] += molecule[atom[bond[1][1]].mol][0]
				molecule[atom[bond[1][0]].mol][0].sort()
				molecule[atom[bond[1][0]].mol][1] = 'changed'
				molecule[atom[bond[1][1]].mol][0] = []
				molecule[atom[bond[1][1]].mol][1] = ''
				for j in molecule[atom[bond[1][0]].mol][0]: atom[j].mol = atom[bond[1][0]].mol
			# . isomerization
			else: molecule[atom[bond[1][0]].mol][1] = 'changed'
		return molecule, atom

	def chkReactions(self, Old, New, Bond):
		reaction = []
		Molecule = Old[0]; Atom = Old[1]
		molecule = New[0]; atom = New[1]

		# . connection between previous and current molecules
		#   via broken bonds
		for bond in Bond[0]:
			reac = [[Molecule[Atom[bond[1][0]].mol]], []]
			if atom[bond[1][0]].mol == atom[bond[1][1]].mol:
				reac[1] = [molecule[atom[bond[1][0]].mol]]
			else: reac[1] = [molecule[atom[bond[1][0]].mol], molecule[atom[bond[1][1]].mol]]
			subnet = False
			for r in reaction:
				subnet = any(A in r[0] for A in reac[0]) or any(B in r[1] for B in reac[1])
				if subnet:
					[r[0].append(A) for A in reac[0] if A not in r[0]]
					[r[1].append(B) for B in reac[1] if B not in r[1]]
					break
			if not subnet: reaction.append(reac)

		# . connection between current and previous molecules
		#   via formed bonds
		for bond in Bond[1]:
			reac = [[], [molecule[atom[bond[1][0]].mol]]]
			if bond[1][1] not in Molecule[Atom[bond[1][0]].mol][0]:
				reac[0] = [Molecule[Atom[bond[1][0]].mol], Molecule[Atom[bond[1][1]].mol]]
			else: reac[0] = [Molecule[Atom[bond[1][0]].mol]]
			subnet = False
			for r in reaction:
				subnet = any(A in r[0] for A in reac[0]) or any(B in r[1] for B in reac[1])
				if subnet:
					[r[0].append(A) for A in reac[0] if A not in r[0]]
					[r[1].append(B) for B in reac[1] if B not in r[1]]
					break
			if not subnet: reaction.append(reac)

		# . algorithm of merging reactions requires final check
		for r in reaction:
			for reac in reaction:
				subnet = any(A in r[0] for A in reac[0] if r != reac) or any(B in r[1] for B in reac[1] if r != reac)
				if subnet:
					[r[0].append(A) for A in reac[0] if A not in r[0]]
					[r[1].append(B) for B in reac[1] if B not in r[1]]
					del reaction[reaction.index(reac)]

		# Sort molecules by their SMILES representation (second element) for consistent ordering
		def mol_sort_key(mol):
			return (mol[1] if isinstance(mol[1], str) else '', mol[0] if isinstance(mol[0], list) else [])
		return [[sorted(r[0], key=mol_sort_key), sorted(r[1], key=mol_sort_key)] for r in reaction]

	def filterRecrossing(self, Reaction, Timestep, Filter, Debug=False):
		times = sorted(Reaction)
		if Timestep not in times: return False	# exit point
		# . copy Reaction in a way that changes in 'reaction'
		#   do not affect the corresponding values in 'Reaction'
		#   (deepcopy)
		reaction = {}
		for t in Reaction: reaction[t] = list(Reaction[t])

		idx = times.index(Timestep)
		irec = 0
		for i in xrange(len(times)):
			#if times[i] <= Timestep-Filter:
			if times[i] >= Timestep-Filter:
				irec = i
				break
		revTime = times[irec:idx][::-1]

		# . loop over all current reactions
		for r in Reaction[Timestep]:
			tmp = {Timestep: [r]}
			prod = []
			for mol in r[1]: prod.append(mol)
			if Debug:
				print()
				print('>>> DEBUG: check recorssing filter')
				print('>>> timestep:', Timestep)
				print('>>> reaction:', r)
				print('>>> initial', prod)
			# . loop backward over time
			i = 0
			while prod and i < len(revTime):
				t = revTime[i]
				for reac in Reaction[t]:
					source = []
					for mol in reac[0]: source += mol[0]
					target = []
					for mol in prod: target += mol[0]
					if any(a in source for a in target):
						# . whenever an atom of the final products participate on
						#   a reaction, it has to be filtered in case of recorssing
						if t in tmp: tmp[t].append(reac)
						else: tmp[t] = [reac]
						# . add products which contain atoms which are not in the
						#   initial list of product's atoms. That means that some
						#   sort of coupling with other molecules is taking place
						for mol in reac[1]:
							if any(a not in target for a in mol[0]):
								prod.append(mol)
								if Debug:
									print('>>>', reac)
						# . remove products which have been reactants of previous
						#   reactions
						for mol in reac[0]:
							if mol in prod:
								prod.remove(mol)
				if Debug:
					print('>>>', prod)
				i += 1
			if not prod:
				for t in tmp:
					for r in tmp[t]:
						try: reaction[t].remove(r)
						except: self.log.printIssue(Text='Removing recorssing reaction failed, since already removed (presumably due to previous filtering).', Fatal=False)

		# . remove self reaction without change in chemical
		#   composition
		for r in Reaction[Timestep]:
			if r in reaction[Timestep] and all(mol in r[1] for mol in r[0]):
				reaction[Timestep].remove(r)

		return reaction


if __name__ == '__main__':
	log = Log.Log(Width=70)
	save = 1000

	text = ['<source file> [<work file>] [-start <start time>] [-mem <memory in bytes>] [-cut <static bond order cutoff>] [-n <number of steps>] [-i <element ID in ReaxFF>:<atomic number of element>] [-all] [-norec <recsteps>] [-skip <steps>]',
		'options (for latest <source file>):',
		'-start: timestep to start reading at, except the latest timestep in a <work file> exceeds the <start time> (default=0)',
		'-mem: bytes of memory available for reading from the bond order file (default=10000)',
		'-cut: static bond order cutoff which is used to eliminate long range interactions (default=0.5)',
		'-n: set number of steps for processing; to run until end of file is reached use negative value or zero (default=0)',
		'-i: define element identifier (without identifiers the code can not process data). Note: each element has to be given in a separate -i option (e.g. -i 1:6 -i 2:1, for ID 1 being carbon and ID 2 being hydrogen)',
		'-all: remove <source file> binding of element identifiers. Each identifier given in the command line is copied to all bond order files',
		'-norec: filter-period for fast back- and forth reactions. Note: For very reactive systems, recrossing events and "normal" fast back- and forth reactions can occur on the same timescale!',
		'-skip: analyze only each <steps>th entry of the connectivity file']
	log.printHead(Title='Mo/O/S ReaxFF Trajectory Post-Processing', Version='project workflow', Author='Reax-rate workflow', Email='', Text='\n\n'.join(text))

	if len(sys.argv) > 1: argv = sys.argv
	else:
		log.printComment(Text=' Use keyboard to type in filenames, identifiers and optional parameters. The <return> button will not cause leaving the input section. Use <strg>+<c> or write "done" to proceed.', onlyBody=False)
		argv = ['input']; done = False
		while not done:
			try: tmp = input('')
			except: done = True
			if 'done' in tmp.lower(): done = True
			else:
				if '!' in tmp: argv += tmp[:tmp.index('!')].split()
				else: argv += tmp.split()

	log.printBody(Text='Reading files ...', Indent=0)

	filename = []
	work = {}
	identify = {}
	id_all = False
	start = {}
	storage = {}
	static = {}
	n = {}
	recrossing = True
	recsteps = 0
	skip = 1
	i = 1
	while i < len(argv):
		if argv[i].lower() == '-start' and filename:
			try: start[filename[-1]] = int(argv[i+1]); i += 1
			except: log.printIssue(Text='-start: option expected integer, got string/nothing and will use default=0 for '+filename[-1], Fatal=False)
		elif argv[i].lower() == '-mem' and filename:
			try: storage[filename[-1]] = int(argv[i+1]); i += 1
			except: log.printIssue(Text='-mem: option expected integer, got string/nothing and will use default=10000 for '+filename[-1], Fatal=False)
		elif argv[i].lower() == '-cut' and filename:
			try: static[filename[-1]] = float(argv[i+1]); i += 1
			except: log.printIssue(Text='-cut: cutoff option expected float, got string/nothing and will use default=0.5 for '+filename[-1], Fatal=False)
		elif argv[i].lower() == '-n' and filename:
			try: n[filename[-1]] = int(argv[i+1]); i += 1
			except: log.printIssue(Text='-n: steps option expected integer, got string/nothing and will use default=0 for '+filename[-1], Fatal=False)
		elif argv[i].lower() == '-i' and filename:
			try: tmp = argv[i+1].split(':'); int(tmp[0]); int(tmp[1]); i += 1
			except: log.printIssue(Text='-i: identify option expected additional argument to define an elements identifier. Supply as follows:\n\n-i <element ID in ReaxFF>:<atomic number of element>', Fatal=True)
			if len(tmp) != 2: log.printIssue(Text='-i: identify option expected argument seperated by single ":". Supply as follows:\n\n-i <element ID in ReaxFF>:<atomic number of element>', Fatal=True)
			else:
				if filename[-1] in identify: identify[filename[-1]][int(tmp[0])] = int(tmp[1])
				else: identify[filename[-1]] = {int(tmp[0]): int(tmp[1])}
		elif argv[i].lower() == '-all': id_all = True
		elif argv[i].lower() == '-norec':
			recrossing = False
			try: recsteps = int(argv[i+1]); i += 1
			except: log.pintIssue(Text='-norec: option expected integer, got string/nothing and will use default=0 / no filter', Fatal=False)
		elif argv[i].lower() == '-skip':
			try: skip = int(argv[i+1]); i += 1
			except: log.printIssue(Text='-skip: option expected integer, got string/nothing and will use default=1', Fatal=False)
		else:
			try: line = open(argv[i], 'r').readline()
			except: log.printIssue(Text='attempt to read from '+argv[i]+' failed. Please check whether file is broken or does not exist. File will be ignored ...', Fatal=False); line = ''
			if 'Timestep' in line: filename.append(argv[i])
			elif 'WORK' in line: work[line.split()[1]] = argv[i]
		i += 1
	if len(filename) > len(set(filename)):
		filename = set(filename)
		log.printIssue(Text='redundant filenames found, condensing to unique set of files', Fatal=False)

	if id_all:
		for f in filename:
			if f not in identify: identify[f] = {}
		for f in filename:
			for g in identify:
				for i in identify[g]:
					if i not in identify[f]: identify[f][i] = identify[g][i]
	for f in filename:
		if f not in start: start[f] = 0
		if f not in storage: storage[f] = 10000
		if f not in static: static[f] = 0.5
		if f not in n: n[f] = 0
		if f not in identify: log.printIssue(Text='no identifier(s) for '+f+' found. Please restart the code with all required identifier. Supply as follows:\n\n-i <element ID in ReaxFF>:<atomic number of element>', Fatal=True)

	def readWork(Work):
		reader = open(Work, 'r')
		line = reader.readline(); done = False
		worktime = -1; reaction = {}
		while not done:
			words = reader.readline().split(':')
			if len(words) > 1:
				if int(words[0]) not in reaction:
					reaction[int(words[0])] = [[words[1].split('\n')[0].split(', '), words[2].split('\n')[0].split(', ')]]
				else:
					reaction[int(words[0])] += [words[1].split('\n')[0].split(', '), words[2].split('\n')[0].split(', ')]
			elif words[0]: worktime = int(words[0].split('\n')[0])
			else: done = True
		reader.close()
		if worktime == -1 or worktime < max(reaction): worktime = max(reaction)
		return worktime, reaction

	reaction = {}
	worktime = {}
	if filename:
		if any(f in work for f in filename):
			log.printComment(Text='Bond order files with work data', onlyBody=False)
			log.printBody(Text=', '.join(f for f in filename if f in work), Indent=1)
		if any(f not in work for f in filename):
			log.printComment(Text='Bond order files without work data', onlyBody=False)
			log.printBody(Text=', '.join(f for f in filename if f not in work), Indent=1)
		if any(f not in filename for f in work):
			log.printComment(Text='Additional work files (<work file>: <source file>)', onlyBody=False)
			log.printBody(Text=', '.join(work[f]+': '+f for f in work if f not in filename), Indent=1)
		log.printBody(Text='', Indent=1)
		for f in filename:
			if f in work:
				worktime[f], tmp = readWork(work[f])
				for time in tmp:
					if time in reaction: reaction[time] += tmp[time]
					else: reaction[time] = tmp[time]
				log.printBody(Text='timesteps '+repr(min(tmp))+' to '+repr(worktime[f])+' of "'+f+'" read from "'+work[f]+'"', Indent=1)
				if worktime[f] < start[f]: worktime[f] = start[f]
		for f in work:
			if f not in filename:
				wt, tmp = readWork(work[f])
				for time in tmp:
					if time in reaction: reaction[time] += tmp[time]
					else: reaction[time] = tmp[time]
				log.printBody(Text='timesteps '+repr(min(tmp))+' to '+repr(wt)+' of "'+f+'" read from "'+work[f]+'"', Indent=1)
		if work: log.printBody(Text='', Indent=0)
	elif work:
		log.printComment(Text='Work files (<work file>: <source file>)', onlyBody=False)
		log.printBody(Text=', '.join(work[f]+': '+f for f in work)+'\n', Indent=1)
		for f in work:
			wt, tmp = readWork(work[f])
			for time in tmp:
				if time in reaction: reaction[time] += tmp[time]
				else: reaction[time] = tmp[time]
			log.printBody(Text='timesteps '+repr(min(tmp))+' to '+repr(wt)+' of "'+f+'" read from "'+work[f]+'"', Indent=1)
		log.printBody(Text='', Indent=0)
	else: log.printIssue(Text='No input files found ...', Fatal=True)

	if filename: log.printBody(Text='Processing files ...', Indent=0)
	for f in filename:
		if f not in work: worktime[f] = start[f]
		if n[f] <= 0: run = 'all'
		else: run = repr(n[f])
		log.printBody(Text=f+' reading '+run+' steps, starting at timestep '+repr(worktime[f])+', using '+repr(storage[f])+' bytes memory, a static cutoff of '+repr(static[f])+', considering '+repr(recsteps)+' steps for recrossing and reading each '+repr(skip)+'th step of connectivity.\nIdentifying '+', '.join(repr(key)+': '+repr(identify[f][key]) for key in identify[f]), Indent=1)
		reader = open(f, 'r')
		proc = Processing(Reader=reader, Identify=identify[f], Start=worktime[f], Storage=storage[f], Static=static[f])
		done = False; i = 0
		if f in work: timestep, tmp = proc.processStep(Recrossing=recrossing)
		else:
			work[f] = f+'.reac'
			# Fixed: Remove filename from WORK line to match analyzing.py's readWork() expectation
			open(work[f], 'w').write('WORK <temperature> <volume> <timestep>\n')
		while not done:
			timestep, tmp = proc.processStep(Recrossing=recrossing, Steps=recsteps, Skip=skip, Close=True)
			if timestep >= 0:
				if timestep not in reaction: reaction[timestep] = []
				for t in tmp:
					if t not in reaction: reaction[t] = []
					reaction[t] += tmp[t]
					for r in tmp[t]:
						reac = ','.join(mol[1] for mol in r[0])+':'+','.join(mol[1] for mol in r[1])
						log.printBody(Text=repr(t)+':'+reac, Indent=2)
						open(work[f], 'a').write(repr(t)+':'+reac+'\n')
				if i%save == 0 and i != 0: reaction[timestep].append('')
				i += 1
				if n[f] > 0 and i > n[f]: done = True
			else:
				done = True
				timestep = abs(timestep)
				for t in tmp:
					if t not in reaction: reaction[t] = []
					reaction[t] += tmp
					for r in tmp[t]:
						reac = ','.join(mol[1] for mol in r[0])+':'+','.join(mol[1] for mol in r[1])
						log.printBody(Text=repr(t)+':'+reac, Indent=2)
						open(work[f], 'a').write(repr(t)+':'+reac+'\n')
		reader.close()
