# Mini Design Guide

## Owner's Structural Design Criteria: Tamarack Ridge Distribution Center, Building 2

Document TRL-DC2-S-001, Revision C. Issued by Tamarack Ridge Logistics (the Owner) to the structural engineer of record.

**THIS IS A TEACHING DOCUMENT. IT MUST NOT BE USED FOR DESIGN.**

**It was written for the course CIV E 789 B3, Civil Engineering Applications of Agentic AI. The owner, the building, the people, and the firms named in it are fictitious. Its numbers are the guide's teaching values. They were chosen for the course's examples and exercises, and many of them differ on purpose from the values of any building code or design standard. Nothing in this document is taken from, or replaces, a building code or a standard.**

How to read it: every requirement is a numbered clause, and a clause is referred to by its number (for example "clause 4.3"). Tables are clauses too and are referred to by their table number (for example "Table 8.2"). A clause applies as a whole; a rule is not to be read without its conditions.

## 1. Scope and general

### 1.1 Purpose

This document gives the Owner's structural design criteria for Building 2 of the Tamarack Ridge Distribution Center. It tells the engineer which loads, limits, and details the Owner asks for where they differ from, or add to, the usual practice of the engineer's office. It covers the steel superstructure, the elevated floors, and the concrete elements listed in Table 8.2. It does not cover the foundations, the racking, or the conveyor supports, which are designed by others.

### 1.2 The building

Building 2 is a single-story warehouse, 96 m by 168 m in plan, with a clear height of 11.4 m under the roof framing. Inside it are two elevated floors: a storage mezzanine, 24 m by 60 m, with its floor 5.2 m above the warehouse slab, and a two-story office block, 18 m by 42 m, at the south end. The column grid of the warehouse is 12 m by 14 m. Grid lines 1 to 9 run north to south and lines A to M run east to west.

### 1.3 Order of precedence

Where this document asks for more than the building code in force, this document governs. Where it asks for less, the building code governs and the engineer reports the difference to the Owner's representative. Where this document and the drawings disagree, the engineer stops work on the item and reports the conflict in writing within 5 working days. The Owner's representative for this document is the Manager of Facilities Engineering.

### 1.4 Units

All calculations and drawings use SI units. Lengths are given in meters in text and in millimeters on drawings and in section tables. Forces are in kilonewtons, moments in kilonewton meters, area loads in kilopascals, and stresses in megapascals. A value taken from a supplier's document in other units is converted in the calculation, and the calculation shows the original value and its unit.

### 1.5 Definitions

A storage mezzanine is an elevated floor inside the warehouse on which goods are stored, whether on shelving, on pallets, or on the floor. An office floor is an elevated floor of the office block. A floor member is a beam, girder, or joist that carries an elevated floor. The span of a member is the distance between the centers of its supports. A member of a storage mezzanine remains a mezzanine member even where an office or a lunch room has been built on part of the mezzanine.

### 1.6 Requests to deviate

A request to deviate from a clause is made on Form DR-2 and names the clause, the reason, and the effect on cost and schedule. The Owner's representative answers within 10 working days. A deviation that has not been answered in writing is not approved. Approved deviations are listed on the general notes drawing with their form numbers.

## 2. Design basis

### 2.1 Design life

The structure is designed for a service life of 60 years. Elements that are meant to be replaced during that time (dock bumpers, joint sealants, column guards) are listed by the engineer with their expected replacement interval.

### 2.2 Importance category

The Owner assigns Building 2 to Importance Category L2 (Logistics). The category is the Owner's own and belongs to no building code. For a building in Category L2, snow and wind loads from the building code are multiplied by 1.10 before they enter any load combination. Dead and live loads are not multiplied: their factor for Category L2 is 1.00. Buildings 1 and 3 of the site are in Category L1, for which all four factors are 1.00.

### 2.3 Structural steel

Rolled W shapes and hollow sections have a specified yield strength of 350 MPa. Plates and angles have a specified yield strength of 300 MPa. The modulus of elasticity of steel is taken as 200,000 MPa. Steel of a higher strength is not used without a deviation under clause 1.6, because the Owner keeps replacement stock of these two grades only.

### 2.4 Concrete and reinforcing steel

The specified concrete strength of each element is given in Table 8.2. Reinforcing bars have a specified yield strength of 400 MPa. Where a calculation or a request does not state the grade of the reinforcing steel, 400 MPa is taken and the calculation lists it as an assumption. No assumption is made for a concrete strength that is not stated: the engineer asks.

### 2.5 Future expansion

The east wall on grid line 9 will be removed when Building 2 is extended. Columns on grid line 9 are therefore designed for a factored axial load 15 percent above the calculated one, and their base plates and anchor rods for the same increase. No bracing is placed in the east wall.

## 3. Loads

### 3.1 Table 3.1: Uses and live loads

The specified live load on a floor or roof area is taken from Table 3.1 for the use of the area. The use is chosen by clause 3.2. The load that belongs to a use is always read from this table and is never estimated.

| Use | Key | Live load (kPa) |
|---|---|---|
| Residential | `residential` | 1.9 |
| Office | `office` | 2.4 |
| Classroom | `classroom` | 2.4 |
| Assembly | `assembly` | 4.8 |
| Retail | `retail` | 4.8 |
| Corridor or exit | `corridor_or_exit` | 4.8 |
| Light storage | `light_storage` | 4.8 |
| Heavy storage | `heavy_storage` | 7.2 |
| Mechanical room | `mechanical_room` | 3.6 |
| Parking for cars | `parking_for_cars` | 2.4 |
| Roof without access | `roof_without_access` | 1.0 |

### 3.2 Choosing a row of Table 3.1

The use is chosen from what the description says the floor carries in service: the people, the goods, or the equipment. The name of the room alone does not decide. Take rules (a) to (l) in order and stop at the first one that fits. An answer is either one row of Table 3.1 or "cannot tell" (key `cannot_tell`). When the answer is "cannot tell", the engineer asks the Owner's representative and does not pick the heaviest row to be safe.

(a) Not enough to choose. The description names no activity and no contents (a room number alone, "multi-purpose", "flex space", "shell space", "tenant area"), or says that the use is not yet decided, or fits one of the rules below but leaves out the fact that the rule asks for (how goods are stored or how high, or the number of seats of a meeting room): cannot tell.

(b) Outside the table. The floor carries vehicles other than passenger cars (trucks, vans, forklifts, or other ride-on equipment), production or packaging machinery, or tanks of liquid: the table has no row, and the answer is cannot tell. A pallet jack moved by hand is not a vehicle.

(c) Circulation. Corridors, stairs, landings, ramps for people, vestibules, entrance lobbies, and any route that people use to leave the building: corridor or exit, whatever rooms they serve.

(d) Storage. Light storage, where goods are kept on the floor or on shelving, not on pallets or racking, and the description gives a stored height of not more than 2.4 m. Heavy storage, where goods are on pallets or racking, or are stored higher than 2.4 m, or are held in compact (mobile) shelving or in a stack room for books or paper. A closet or cupboard of less than 6 square meters is not a storage area: it takes the use of the room it opens from.

(e) Building equipment. A room that holds equipment serving the building (air handling, boilers, pumps, electrical switchgear, communications or server racks, an elevator machine): mechanical room.

(f) Instruction. A room with desks or tables for teaching or training: classroom, whatever the number of seats.

(g) Gathering. A room or area where people gather, eat, exercise, wait, or read: lunch rooms, cafeterias, fitness rooms, reading areas, waiting areas, occupied roof terraces, and meeting rooms with seats for more than 12 persons: assembly.

(h) Sales. A floor area open to customers for the sale or display of goods, with the goods on display: retail.

(i) Desk work. Offices, open-plan work areas, reception desks, dispatch and control rooms, copy rooms, meeting rooms with seats for 12 persons or fewer, and the washrooms and locker rooms that serve them: office. Ordinary filing cabinets are part of an office.

(j) Living and sleeping. Suites, bunk rooms, and rest rooms with beds: residential.

(k) Cars. Parking and driving aisles for passenger cars only: parking for cars.

(l) Roofs. A roof that is reached only for maintenance: roof without access.

Two uses in one area. Where the description gives two different activities or contents for one undivided area (for example an office with shelving for boxed files along one wall), each is taken through rules (a) to (l) separately and the area takes the row with the higher live load. If either one gives "cannot tell", the answer is cannot tell.

### 3.3 Dead loads

Dead load is the weight of the structure and of everything fixed to it. The weight of the framing is calculated from the members chosen. Allowances for fixed items that are not on the structural drawings are taken from Table 8.3 and are added as dead load, not as live load. Movable shelving, racking, and stored goods are live load and are covered by Table 3.1.

### 3.4 Concentrated load on a storage mezzanine

In addition to the uniform live load, the deck and the floor members of a storage mezzanine are checked for one concentrated live load of 9 kN on an area of 300 mm by 300 mm, placed anywhere on the floor. The concentrated load and the uniform live load are not applied together on the same member.

### 3.5 Load combinations

For gravity loads the factored load is the larger of (a) 1.4 times the dead load, and (b) 1.25 times the dead load plus 1.5 times the live load. In short form: 1.4D, and 1.25D + 1.5L. Combinations that include snow, wind, or earthquake are taken from the building code in force, with the factors of clause 2.2, and are outside this document.

### 3.6 No reduction of live load

No reduction of the live load for the size of the supported area is taken for any member of Building 2: beams, girders, columns, or foundations. The Owner fills storage areas completely and moves stock between them without notice.

### 3.7 Rack post loads on the slab on grade

The warehouse slab on grade is designed for rack posts of 62 kN each, on base plates of 130 mm by 130 mm, with posts in pairs 280 mm apart back to back. The rack supplier confirms the post loads before the slab drawings are issued for construction.

### 3.8 Posting of floor loads

Each storage mezzanine and each storage room on an elevated floor has a sign at every stair that leads to it. The sign states the use from Table 3.1, the live load in kPa, and the largest stored height that clause 3.2 allows for that use. The engineer shows the text of each sign on the general notes drawing.

### 3.9 Roof loads

The roof of the warehouse is a roof without access under Table 3.1. Its snow load is taken from the building code in force and multiplied by the factor of clause 2.2. A collateral dead load for sprinklers, lighting, and cable trays is added from Table 8.3. Roof-mounted equipment heavier than 4 kN per unit is carried by its own framing and is shown on the drawings.

## 4. Serviceability

### 4.1 General

Deflections and drift are calculated under specified (unfactored) loads with the modulus of elasticity of clause 2.3. A deflection limit is written as the span divided by a number; a larger number is a stricter limit. Where two limits apply to one member, the stricter one governs.

### 4.2 Deflection of floor members

For a floor member of the office block, and for any floor member that clause 4.3 does not cover, the deflection under live load is not more than span/400, and the deflection under dead load plus live load is not more than span/270.

### 4.3 Deflection of storage mezzanine members

For a floor member of a storage mezzanine, the deflection under live load is not more than span/450. The Owner asks for this stricter limit because the shelving and the order-picking equipment on the mezzanine need a level floor. The limit applies whichever row of Table 3.1 is used for the mezzanine.

### 4.4 Deflection of roof members

For a roof member, the deflection under snow load is not more than span/260. Where a roof member carries a suspended unit heater, a sprinkler main, or a ceiling, the limit is span/320.

### 4.5 Members that carry two kinds of floor

A girder or column-line beam that carries a storage mezzanine on one side and an office floor on the other is loaded on each side with the live load that Table 3.1 gives for that side, and it meets the stricter of the limits of clause 4.2 and clause 4.3.

### 4.6 Lateral drift

Under specified wind load the drift of any story is not more than the story height divided by 440. For the storage mezzanine, which is braced separately from the warehouse, the limit is the height of the mezzanine floor divided by 520, because the racking beside it has little clearance.

### 4.7 Floor vibration

The lowest natural frequency of an office floor bay is not less than 5.5 Hz. For a storage mezzanine bay the limit is 4.0 Hz. The frequency is calculated with the dead load and one tenth of the live load of Table 3.1 as mass.

### 4.8 Level of the slab on grade

The warehouse slab on grade is finished to a level tolerance of 3 mm under a 3 m straightedge in the rack aisles and 6 mm elsewhere. The office slab on grade is finished to 8 mm under a 3 m straightedge.

## 5. Structural steel

### 5.1 Resistance factor

The resistance factor for structural steel members in bending, shear, and axial compression or tension is 0.90. Connections are designed by the fabricator's engineer to the forces shown on the drawings and to clause 5.6.

### 5.2 Compressive resistance of a column

The factored compressive resistance of a steel column is the resistance factor of clause 5.1, times the cross-sectional area, times the yield strength, divided by the following quantity: one plus the slenderness parameter raised to the power 2n, the whole raised to the power 1/n. The exponent n is 1.34. The slenderness parameter is the effective length divided by the radius of gyration, multiplied by the square root of the ratio of the yield strength to pi squared times the modulus of elasticity. In this clause the effective length is given in meters, as on the Owner's column schedules, and the radius of gyration in millimeters, as in the section tables, so the two are brought to the same unit before they are divided. The area is in square millimeters and the yield strength and the modulus of elasticity (clause 2.3) are in megapascals, which gives the resistance in newtons; it is reported in kilonewtons. The effective length is the full height between floors or braced points, with a factor of 1.0, and the radius of gyration is the one about the weak axis unless the column is braced about that axis.

### 5.3 Camber

A steel floor beam or girder with a span of more than 9.5 m is cambered for 80 percent of its calculated dead load deflection. Members with shorter spans are not cambered. Camber does not replace stiffness: a cambered member is still subject to the limit of clause 4.2.

### 5.4 Smallest members

A floor beam of a storage mezzanine is not shallower than 250 mm nominal depth. A column is not smaller than a W200 shape or a hollow section 152 mm square. The wall of a hollow section is not thinner than 6.4 mm. These lower bounds apply even where a smaller member passes every check.

### 5.5 Column splices

Column splices in the office block are placed 1.1 m above the finished floor. Columns of the warehouse and of the storage mezzanine are made in one piece and are not spliced.

### 5.6 Beam connections

Each beam end connection has at least three bolts of 20 mm diameter and is designed for the factored shear on the drawings, and for not less than 65 kN. Beam ends are not coped by more than one fifth of the beam depth.

### 5.7 Column bases

A column base plate is not thinner than 22 mm and has four anchor rods of at least 24 mm diameter, also where the calculation shows that two would do. The grout under a base plate is 40 mm thick.

### 5.8 Protection of columns against impact

A column within 1.5 m of a forklift aisle is designed for a horizontal load of 45 kN applied 0.9 m above the floor, in either direction, as a separate load case with a load factor of 1.0. The column is also given a steel guard that is not connected to it.

### 5.9 Coating

Steel inside the warehouse is given one shop coat of primer. Steel within 3 m of a dock door, and all steel of the battery charging area, is hot-dip galvanized.

## 6. Concrete

### 6.1 Resistance factors

The resistance factor is 0.65 for concrete and 0.85 for reinforcing bars.

### 6.2 Concrete cover

The clear cover to the outermost reinforcement, stirrups included, is 45 mm for beams and columns inside the building, 55 mm for elements at the docks and for any surface that is washed down, and 80 mm for concrete placed against earth.

### 6.3 Reinforcement of beams

Stirrups are 10M bars or larger, at a spacing of not more than 240 mm. In a beam narrower than 350 mm the main bars are not larger than 25M. Main bars are placed in one layer wherever the clear spacing between them is at least 35 mm; a second layer needs the approval of the Owner's representative.

### 6.4 Slab on grade

The warehouse slab on grade is 190 mm thick and the office slab on grade is 130 mm thick. Sawn joints are spaced at not more than 4.2 m in each direction and are placed on the column grid lines wherever the grid allows.

### 6.5 Lap splices

Lap splices of main bars are 46 bar diameters long and are staggered so that not more than half of the bars are spliced at one section. Bars are not spliced within the middle third of a beam span.

## 7. Details and documents

### 7.1 Calculation notes

Every calculation note names the clauses of this document that it used, by number, and lists every assumption separately from the given data. A value that this document gives is quoted with its clause number, not from memory.

### 7.2 Openings in a mezzanine floor

An opening in a mezzanine floor that is larger than 350 mm on any side is framed with beams on all four sides. Smaller openings are reinforced as the deck supplier directs.

### 7.3 Guards at mezzanine edges

The open edge of a mezzanine has a guard 1,150 mm high, designed for a horizontal load of 1.2 kN per meter at its top. A pallet gate in the guard is designed for the same load. A toe plate 120 mm high runs along the whole edge.

### 7.4 Stairs

Each stair to a storage mezzanine is at least 1,200 mm wide between handrails and is designed for the corridor or exit row of Table 3.1. The storage mezzanine has not fewer than three stairs, and no point of the mezzanine floor is farther than 28 m from one of them.

### 7.5 Records at handover

At handover the engineer gives the Owner the calculation notes, the analysis model files, and a one-page list of the design loads of every elevated floor by room. The list is kept in the facilities office and is the basis of the signs of clause 3.8.

## 8. Tables

### 8.1 Table 8.1: Column sections kept in the Owner's stock

Columns of the storage mezzanine are chosen from the shapes of Table 8.1, which the Owner keeps as replacement stock. The area and the weak-axis radius of gyration are the values to be used in clause 5.2.

| Shape | Area (mm2) | Radius of gyration, weak axis (mm) | Mass (kg/m) |
|---|---|---|---|
| W200x36 | 4568 | 40.9 | 35.7 |
| W250x73 | 9290 | 64.5 | 72.9 |
| W310x97 | 12323 | 76.7 | 96.7 |

### 8.2 Table 8.2: Specified concrete strength by element

| Element | Strength (MPa) |
|---|---|
| Footings and pile caps | 25 |
| Warehouse slab on grade | 32 |
| Office slab on grade | 25 |
| Elevated slabs, beams, and columns | 30 |
| Dock aprons and ramps | 35 |

### 8.3 Table 8.3: Allowances added to the dead load

| Area | Item | Allowance (kPa) |
|---|---|---|
| Office floors | Partitions | 1.1 |
| Office floors | Ceiling, ducts, and lighting | 0.45 |
| Storage mezzanine | Sprinklers and lighting under the floor | 0.4 |
| Warehouse roof | Collateral load: sprinklers, lighting, cable trays | 0.35 |
| Warehouse roof | Roofing and insulation | 0.55 |

End of document TRL-DC2-S-001, Revision C. **Teaching document: not for design.**
